.. title: A Primer on Policy Gradients
.. slug: rl-math
.. date: 2026-10-22 15:30:46 UTC-04:00
.. tags: rl, reinforcement learning, policy gradients, math, mathjax
.. category:
.. link:
.. description:
.. type: text

It's been a long time coming, but I finally got around to going deeper on
reinforcement learning.  In my experience, RL comes up a lot less often in real
world problem (that I've worked on) compared to other areas in ML so I really
never spent a lot of time digging into it simply because I didn't need to.  In
cases where it might have fit, usually a simpler solution like a `contextual
bandits <https://en.wikipedia.org/wiki/Multi-armed_bandit#Contextual_bandit>`__
or some more hacky supervised learning method was good enough.  But now
that RL is used heavily in LLM post-training and related areas I thought I
should have a deeper (read mathematical) understanding of it.

In the spirit of trying to keeping things shorter [#]_ (which I've failed at
in this post), it's going to be a concise primer on just the policy gradients
branch of reinforcement learning.  I got inspired to dig deeper after watching
Nathan Lambert's RLHF course [Lambert]_.  As usual, I dig into the math and 
put it in context to gain a deeper intuition.  I'm hoping this post will strike
a good balance of intuition and rigour for some of the big concepts in RL,
which have not been obvious to me until recently.


.. TEASER_END
.. section-numbering::
.. raw:: html

    <div class="card card-body bg-light">
    <h1>Table of Contents</h1>

.. contents::
    :depth: 3
    :local:

.. raw:: html

    </div>
    <p>


Background
==========

Expectations, Monte Carlo Estimation, and Importance Sampling
-------------------------------------------------------------

We often want to find the expected value :math:`E_{x\sim P}[\Psi(x)]` of a function
:math:`\Psi(x)` of with respect to a distribution :math:`P`:

.. math::

    E_{x\sim P}[\Psi(x)] = \int f_P(x)\Psi(x) dx \tag{1}

where :math:`f_P(\cdot)` is the probability density function of :math:`P`
(similarly we can use a sum and probability mass function instead when
:math:`P` is discrete).

Equation 1 is often impossible to compute exactly because either
:math:`f_P(\cdot)` or its integral does not have a closed form.  In most cases,
the only thing we do have are samples from our data distribution :math:`P`.
With these samples, we can approximate the expectation assuming 
`IID <https://en.wikipedia.org/wiki/Independent_and_identically_distributed_random_variables>`__ 
samples :math:`x_i` from :math:`P` using 
`Monte Carlo estimation <https://en.wikipedia.org/wiki/Monte_Carlo_method>`__
like so:

.. math::

    E_{x\sim X}[\Psi(x)] = \int f_P(x)\Psi(x) dx \approx \frac{1}{N}\sum_{i=1}^N \Psi(x_i) \tag{2}

Notice that if we have *any* integral of this form, we can do the same
Monte Carlo approximation.  

This idea shows up in
`importance sampling <https://en.wikipedia.org/wiki/Importance_sampling>`__
where instead of sampling from :math:`x\sim P`, we sample from a different
distribution (with the same support) :math:`x\sim Q` instead.  Usually this is
because it'll either reduce variance or when sampling from :math:`P` is
difficult (but where we still have the functional form of the PDF
:math:`f_P(x)`).  Of course, you can't just sample from :math:`Q` and do
nothing else, you need an weighting factor :math:`w(x)=\frac{f_P(x)}{f_Q(x)}`
too.  Putting that together with Equation 2, we get:

.. math::

    E_{x\sim P}[\Psi(x)] &= \int f_P(x) \Psi(x) dx \\
                      &= \int f_P(x) \frac{f_Q(x)}{f_Q(x)} \Psi(x)  dx \\
                      &= \int f_Q(x) [\frac{f_P(x)}{f_Q(x)} \Psi(x) ] dx \\
                      &= E_{x\sim Q}[\frac{f_P(x)}{f_Q(x)} \Psi(x) ] \\
                      &= E_{x\sim Q}[ w(x) \Psi(x)] \\
                      &\approx \frac{1}{N}\sum_{i=1}^N w(x) \Psi(x_i) \\
                      \tag{3}

This importance sampling equation will come in handy later when we want to use data that
wasn't generated directly by the current model being trained.

Log Derivative Trick
--------------------

The `log derivative trick <https://math.stackexchange.com/questions/2554749/whats-the-trick-in-log-derivative-trick>`__
is a common identity that is used in ML to rewrite our loss function to make
our computation simpler.  First take the log-likelihood function that we
typically get see in ML :math:`\log \mathcal{L(\theta;x)} = \log p({\bf x | \theta})`,
which is function of our model parameters :math:`\bf \theta` (recall :math:`\bf x` are our
training data thus constant).  We like to work in log-space because it converts
multiplications into additions, making the computation much simpler.

In neural networks and other areas, we often take the gradient of the
log-likelihood, also known as the
`score function <https://en.wikipedia.org/wiki/Informant_(statistics)>`__ :math:`s(\theta;x)= \nabla \log p({\bf x | \theta})`,
although that name isn't used in ML contexts too often.  We can derive the
trick straight from the definition of the score:

.. math::

   \nabla \log p({\bf x | \theta}) &= \frac{\nabla p({\bf x | \theta})}{p({\bf x | \theta})} && \text{chain rule}\\
   \nabla p({\bf x | \theta}) &= p({\bf x | \theta}) \nabla \log p({\bf x | \theta}) \\
   \tag{4}

Notice the RHS of the second line now has the raw pdf/pmf :math:`p(\cdot)`,
multiplied by the log-likelihood.  When used inside an expectation, this allows
us to reparameterize the expectation and still use our good old log-likelihood.
This will make a bit more sense later when we use it later.

Reinforcement Learning Basics
=============================

Reinforcement Learning and Markov Decision Processes
----------------------------------------------------

`Reinforcement learning (RL) <https://en.wikipedia.org/wiki/Reinforcement_learning>`__
is a branch of machine learning whose goal is to learn an intelligent agent
(not to be confused with an `LLM-based  AI agent <https://en.wikipedia.org/wiki/AI_agent>`__)
that can take actions in a dynamic environment in order to maximize a reward
signal.  The prototypical example of an (RL) agent is a game-playing AI that
selects the next action (e.g. left, right, shoot, etc.) in a computer game where
the reward is the score in the game and with the goal to maximize the score.

As usual, we'll formalize this concept with a **Markov Decision Process (MDP)**
as a 5-tuple :math:`\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)`, where:

* :math:`\mathcal{S}` is a finite set of states.
* :math:`\mathcal{A}` is a finite set of actions.
* :math:`\mathcal{P}` is the state transition probability function: :math:`\mathcal{P}(s' \mid s, a) = P(S_{t+1} = s' \mid S_t = s, A_t = a)`
* :math:`\mathcal{R}` is the reward function: :math:`\mathcal{R}(s, a) = E[R_{t} \mid S_t = s, A_t = a]`
* :math:`\gamma \in [0, 1]` is the discount factor.

Even though it seems like a lot of math, it's actually pretty intuitive. Let's
break it down.
First, it's **"Markov"** because this describes the transition probability
function :math:`\mathcal{P}` through states :math:`\mathcal{S}` -- a `Markov chain
<https://en.wikipedia.org/wiki/Markov_chain>`__.  It's basically a "finite
state machine with probabilistic transitions".  See my `previous post
<link://slug/markov-chain-monte-carlo-mcmc-and-the-metropolis-hastings-algorithm>`__
for an example of Markov Chains.  In our game example, this defines the game
state and how it evolves (potentially non-deterministically) over time (based
on the input player actions).

Next, it's a **Decision Process** because the RL **agent** is concerned with not just
traversing probabilistically through states (Markov chain) but also taking
successive actions :math:`\mathcal{A}` in those states to achieve goal (reward
:math:`\mathcal{R}`).  It takes these actions in the context of an
**environment** defined by the state transitions and rewards.
The **discount factor** :math:`\gamma` defines how much we value rewards we collect
later vs. now.  In our game example, the reward represents the goal of the player,
which is to maximize the "score", and the environment is simply the game engine
and how it responds to your actions.

The following table summarizes this game analogy more concisely.  We'll get more
into the mathematical details in the next subsection.

.. raw:: html

   <style>
   table.rl-table thead th {
       font-size: 1.2rem;
       font-weight: 700;
       padding: 0.0  0.4rem;
       text-align: center;
   }
   /* Force solid black borders onto the specified table and its cells */
   table.rl-table,
   table.rl-table th,
   table.rl-table td {
       border: 1px solid #aaaaaa !important;
       border-collapse: collapse;
   }

   /* Optional: Add minimal padding so your text doesn't touch the black borders */
   table.rl-table th,
   table.rl-table td {
       padding: 6px 12px;
   }
   table.rl-table caption {
    font-weight: bold !important;
    text-align: center !important;
   }
   </style>

.. list-table:: **Table 1: Reinforcement Learning Terminology vs. Game Analogy**
   :widths: 35 65
   :header-rows: 1
   :class: rl-table
   :class: table-bordered

   * * Reinforcement Learning
     * Game Analogy
   * * **Agent**
     * The player controlled by the AI.
   * * **Environment**
     * The game engine itself, including its rules, physics, enemies, and scoring system.
   * * **State** (:math:`s \in \mathcal{S}`)
     * The current game situation, such as the player's position, health, inventory, and nearby enemies.
   * * **Action** (:math:`a \in \mathcal{A}`)
     * A move available to the player, such as moving left, jumping, shooting, or using an item.
   * * | **State-transition function**
       | ( :math:`\mathcal{P}(s' \mid s,a)`)
     * The rules governing how the game changes after the player takes an action. The result may be deterministic or involve randomness.
   * * **Reward function** (:math:`\mathcal{R}(s,a)`)
     * The points or other feedback received after an action, such as earning points for defeating an enemy or losing points for taking damage; it may also be random.
   * * **Discount factor** (:math:`\gamma`)
     * How much the AI player values points earned later compared with points earned immediately.


Policies, Trajectories and Returns
----------------------------------

Now with the formal definition of an MDP out of the way, let's look
at how we actually create an RL agent.  The big idea is that all the
agent does is iteratively *select the next action* :math:`a_t` at time :math:`t`.
As it selects the next action, the environment (a blackbox) updates the state
:math:`s_t \rightarrow s_{t+1}` we observe and tells us our reward :math:`r_t` for taking the
action at that state (:math:`s_t, a_t`).
Thus, an RL agent is just something that is able to to pick the next action
given the current state.

This is can be implemented as a mapping from state to a probability
distribution over actions called a **policy**:

.. math::

    \pi(a|s) = P(A_t=a | S_t=s) \tag{5}

This is typically implemented as a neural network :math:`\pi_{\theta}` parameterized
by :math:`\theta` (you'll also see :math:`\pi^*`, where :math:`*` denotes the
theoretical optimal policy i.e., perfect decisions).  So in this view, our
agent is basically just a neural network that outputs probabilities on what
action to take next. (Note: There are also other indirect ways to define a
policy without having it being generated directly by neural network outputs
that we won't cover here.)

To train the policy, we'll need data.  Data is usually collected in
**episodes**, which are runs in the environment from a clear beginning to an end
point (terminal state of success/failure).  The recorded data path of an
episode comes in the form of a **trajectory** (or **trace**) :math:`\tau` where
you have observed an agent (not necessarily your agent) operating in the
environment.

Formally,
that shows up as a vector:

.. math::

   \tau = (S_0, A_0, R_0, S_1, A_1, R_1, \dots S_T) \tag{6}

This can be thought of as a "recording" of the session explored by the agent.
In the case that the traces are collected (via another
agent, an older version of our agent, by a human, or randomly etc.) and used to train
an agent *after*, it's usually known as **offline** reinforcement learning.
Otherwise if the agent is actively learning while interacting with the
environment it's called **online** reinforcement learning.  Similarly, **on-policy**
refers to the agent learning from data generated from its own policy, whereas
**off-policy** is where the agent can learn from data generated by a different
policy.

Finally, the expected **return** or cumulative discounted reward from time
:math:`t` in state :math:`s` to the end of the trajectory is given by:

.. math::

   G_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k} \tag{7}

The return :math:`G_t` at time :math:`t` basically adds up all the
rewards from now into the future, discounted by an appropriate powers of
:math:`\gamma`.
When talking about the return for a full trajectory :math:`\tau`, we often use
this notation:

.. math::

   R(\tau) = G_0 = \sum_{t=0}^{T-1} \gamma^t r_{t} \tag{8}

Similarly, for a policy :math:`\pi_\theta` sometimes we want to analyze the
probability of seeing an entire trajectory :math:`\tau`.  Since we have a
memoryless Markov process, we can nicely factor our joint trajectory distribution
like so:

.. math::

   p_\theta(\tau) = P(s_0)\prod_{t=0}^{T-1} \pi_\theta(a_t | s_t) P(s_{t+1}|s_t,a_t) \tag{9}

where :math:`P(s_{t+1}|s_t,a_t)` is the probability of our environment moving
from :math:`s_t` to :math:`s_{t+1}` given action :math:`a_t`.  Notice the environmental
factors (:math:`P`) do not depend on :math:`\theta` so when we take the gradient, these will
drop out as we will see later.

Using Equation 8 and 9, our ultimate goal is to maximize the total expected
return of our policy:

.. math::

   E_{\tau \sim p_\theta}[R(\tau)] = \int R(\tau) p_\theta(\tau) d\tau \tag{10}

We'll see that we rarely use Equation 10 to learn our policy because its Monte
Carlo estimator's variance is too high to use directly.


V, Q, Bellman, and Advantage Equations
--------------------------------------

We'll also need to define a few more quantities that will be useful in our
practical implementations of RL.  First up is the **value function** that
estimates the expected future return from time :math:`t`:

.. math::

   V^\pi(s) = E_\pi [ G_t | S_t = s ] \tag{11}

During training, we'll need an estimate of the return from current and future
states to be able to robustly generate a stable learning signal.
Notice that the value function is with respect to a policy since changing the
policy will change the future returns.  Similarly, we rarely have the exact
value function for a policy, so similarly, we often will learn the value
function parameterized by :math:`\phi` and denote it as :math:`V_\phi(s)`.

Next, we have the **Q-function** or action-value function, which is similar to the
value function in that it estimates the future return by specifically taking
action :math:`a` in state :math:`s`.  It's given by:

.. math::

   Q^\pi(s,a) &= E_\pi [ G_t | S_t = s, A_t = a ]  \\
              &= E_\pi[r_t + \gamma V^\pi(s') | S_t = s, A_t = a] \\
   \tag{12}

where :math:`s'` is the next state resulting from taking action :math:`a` in
state :math:`s`.  The Q function can be written in terms of the value function
since its return is just the current action/state's return plus the future
returns from the next state.  We need the expectation in both cases because the
environment and returns can be stochastic so we need to average over the future
potential rewards/trajectories.  Similar to the value function, the Q-function
can also be learned and used to help understand how a policy is doing.  In some
algorithms, the Q-function is used directly to derive a policy since if you
have a good estimate of the Q-function, you can just take the most profitable
action at any given state.

Moving on, MDPs have `optimal substructure
<https://en.wikipedia.org/wiki/Optimal_substructure>`__ because of its Markov
property, which means that you can construct an optimal solution to a bigger
problem given optimal solutions to its subproblems.  All dynamic programming
problems have optimal substructure.  This means for our sequential decision
making RL problem, we can use **Bellman's equation** shown here for the
optimal (:math:`*`) and policy (:math:`\pi`) versions of the Q-function:

.. math::

   Q^*(s, a) &= E[r_t + \gamma \max_{a'} Q^*(s', a') | S_t = s, A_t = a ]
   \\
   Q^\pi(s, a) &= E_\pi[r_t + \gamma \max_{a'} Q^\pi(s', a') | S_t=s, A_t=a]
   \tag{13}

Similar to dynamic programming, we can iteratively apply the Bellman equations
to get convergence.  The optimal version guarantees convergence to optimality
if we have sufficient visits to every action-state pair.  The policy version
has a weaker guarantee to converge to the true action-value of the policy if when
visiting states according to a policy :math:`\pi`.

Lastly, we have the **advantage function** :math:`A^\pi` [#]_, which defines how much
better a specific action is over the average in a current state.  Using the
above equations we can write it out and expand for a given policy :math:`\pi`:

.. math::

   A^\pi(s,a) &= Q^\pi(s, a) - V^\pi(s) \\
    &= E_\pi[r_t + \gamma V^\pi(s') | S_t = s, A_t = a] - V^\pi(s) && \text{Equation 12} \\
   \tag{14}

We'll use a variation of the second version in later sections to help make a
lower variance estimator compared to Equation 10.

Policy Gradients
================

Policy gradients [#]_ are a type of reinforcement learning that aim to directly
learn a policy :math:`\pi_\theta(a|s)`, usually a neural network parameterized
by :math:`\theta`.  Its input is the observed current state of the environment
:math:`s` and its output is a probability distribution over possible actions
:math:`a`.  This forms the agent which sequentially makes decisions to maximize
rewards in a given environment.  

We're going to start with Equation 12, repeated here for convenience:

.. math::

    E_{\tau \sim p_\theta}[R(\tau)] = \int R(\tau) p_\theta(\tau) d\tau \tag{12}

Unfortunately, this is a bit unwieldly to use directly because you have to work
on an *episode* at a time and compute the joint trajectory distribution from
Eq. 9, which includes many different factors that need to be multiplied
together.  Ideally, we could work in :math:`\log` space turning the
multiplications into additions, and correspondingly work on the unit of
individual state transitions rather than the whole episode.  Fortunately,
the Policy Gradient Theorem gives us the theoretical foundation for it, and
with some additions (in later sections) we can create a much more streamlined
algorithm.  This will transform Equation 12 into a simplified gradient update
we can apply as:

.. math::

    \Delta \theta \propto \Psi_t \nabla_\theta \log \pi_\theta(a_t|s_t) \tag{15}

where :math:`\nabla_\theta \log \pi_\theta(a_t|s_t)` is the gradient, and
:math:`\Psi_t` can be thought of a "credit assignment" to scale it.  We can see
how this works in later subsections.  We'll begin with deriving the Policy
Gradient Theorem and then move on to some discussion and others ways to
understand the update.

The Policy Gradient Theorem
---------------------------

The first step in deriving our policy gradient theorem is to define our loss function.
We start at our total expected return in Equation 10  as our loss function:

.. math::

   J(\theta) := E_{\tau \sim p_\theta}[R(\tau)] = \int R(\tau) p_\theta(\tau) d\tau \tag{16}

Now taking the gradient:

.. math::

   \nabla_\theta J(\theta) &= \nabla_\theta \int R(\tau) p_\theta(\tau) d\tau  \\
   &= \int R(\tau) \nabla_\theta p_\theta(\tau) d\tau  \\
   \tag{17}

At this stage, we can't derive a Monte Carlo estimator like in Equation 2 because
:math:`\nabla_\theta p_\theta(\tau)` is not a probability distribution after we apply the
gradient operator.  But we can apply our log derivative trick from Equation 4 to get:

.. math::

   \nabla_\theta J(\theta) &= \int R(\tau) \nabla_\theta p_\theta(\tau) d\tau   \\
   &=  \int R(\tau) p_\theta (\tau) \nabla_\theta \log p_\theta(\tau) d\tau && \text{Equation 4}   \\
   \tag{18}

This transformation brings back a :math:`p_\theta(\cdot)` factor, which allows
us to define a Monte Carlo estimator just like in Equation 2, which gets us one
step closer!
However, notice that Equation 18 is still in terms of the full trajectory :math:`\tau`,
which we mentioned is a bit unwieldly to use.  To solve that, we'll need to use
Equation 9, which writes the probability of the full trajectory in terms of the
state-action transitions.  Starting from the gradient of the log policy
probability from Equation 18:

.. math::

   \nabla_\theta \log p_\theta(\tau)
   &= \nabla_\theta \log \big[ P(s_0)\prod_{t=0}^{T-1} \pi_\theta(a_t | s_t) P(s_{t+1}|s_t,a_t) \big] && \text{Equation 9} \\
   &= \nabla_\theta \big( \log P(s_0) + \sum_{t=0}^{T-1} \log \pi_\theta(a_t | s_t) + \log P(s_{t+1}|s_t,a_t) \big) \\
   &= \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t | s_t) && \text{only }\pi_\theta \text{ is a function of } \theta \\
   \tag{19}

Thus, we get the same expression that we saw in the generic policy gradient update in Equation 15.
Now before we get to the actual estimator, we should notice that return
:math:`R(\tau)` depends on the whole trajectory (e.g.  steps :math:`1\ldots t\ldots T`),
but we're going to update our policy on a single state-action pair (or a batch of them) at time :math:`t`.
This is means we're rewarding (or penalizing) a particular action for things
that had already occurred in the past for time :math:`<t`.  Since the action at
time :math:`t` has no control over previously gained rewards, the expected value of rewards
:math:`<t` should be :math:`0`.  In other words, we should replace total
trajectory return :math:`R(\tau)` with only the future rewards we can affect
:math:`G_t` (Eq. 7).  The proof of this is a bit detailed, so I put it in
Appendix A if you're interested.

By replacing :math:`R(\tau)` with :math:`\gamma^t G_t` (in expectation) with
the :math:`\gamma` to ensure discounting is correct, we can now derive the
*rewards to go* variant of the Policy Gradient Theorem, starting from Equation 18:

.. math::

   \nabla_\theta J(\theta) &= \int R(\tau) p_\theta (\tau) \nabla_\theta \log p_\theta(\tau) d\tau  \\
   &= \int R(\tau) p_\theta (\tau) \sum_{t=0}^{\infty} \nabla_\theta \log \pi_\theta(a_t | s_t) d\tau && \text{Equation 19}\\
   &= \int p_\theta (\tau) \sum_{t=0}^{\infty} R(\tau) \nabla_\theta \log \pi_\theta(a_t | s_t) d\tau \\
   &= E_{\tau \sim p_\theta}[\sum_{t=0}^{\infty} R(\tau) \nabla_\theta \log \pi_\theta(a_t | s_t)] \\
   &= \sum_{t=0}^{\infty} E_{\tau \sim p_\theta}[R(\tau) \nabla_\theta \log \pi_\theta(a_t | s_t)] \\
   &= \sum_{t=0}^{\infty} E_{\tau \sim p_\theta}[\gamma^t G_t \nabla_\theta \log \pi_\theta(a_t | s_t)] && \text{replace }R(\tau)\text{ with } \gamma^t G_t \text{ in expectation}\\
   &= \sum_{t=0}^{\infty} E\big[E[\gamma^t G_t \nabla_\theta \log \pi_\theta(a_t | s_t) \big| a_t, s_t]\big] && \text{law of iterated expecetations} \\
   &= \sum_{t=0}^{\infty} E\big[E[\gamma^t G_t | a_t, s_t] \nabla_\theta \log \pi_\theta(a_t | s_t) \big] && \nabla_\theta \log \pi_\theta(a_t | s_t) \text{ fixed given } a_t, s_t \\
   &= \sum_{t=0}^{\infty} \gamma^t E\big[ Q_t^{\pi_\theta}(s_t,a_t) \nabla_\theta \log \pi_\theta(a_t | s_t) \big] && \text{Equation 12} \\
   &= \sum_{t=0}^{\infty} \gamma^t E\big[ Q^{\pi_\theta}(s_t,a_t) \nabla_\theta \log \pi_\theta(a_t | s_t) \big] && Q_t^{\pi_\theta}(s_t,a_t) = Q^{\pi_\theta}(s_t,a_t) \text{by stationarity and infinite time horizon} \\
   &= \sum_{t=0}^{\infty} \gamma^t 
        \sum_{s} p_{\pi_\theta}(s_t=s) \sum_{a} \pi_\theta(a|s) \cdot
            Q^{\pi_\theta}(s,a) \nabla_\theta \log \pi_\theta(a | s)  \\
   &= \sum_{s} \big(\sum_{t=0}^{\infty} \gamma^t p_{\pi_\theta}(s_t=s) \big)
        \sum_{a} \pi_\theta(a|s) \cdot
            Q^{\pi_\theta}(s,a) \nabla_\theta \log \pi_\theta(a | s)  \\
   &= \sum_{s} \rho_\gamma^\pi(s) \sum_{a} \pi_\theta(a|s) \cdot
            Q^{\pi_\theta}(s,a) \nabla_\theta \log \pi_\theta(a | s)  
           && \text{where }\rho_\gamma^\pi(s) = \sum_{t=0}^{\infty} \gamma^t p_\pi(s_t = s) \\
   &= \frac{1}{1-\gamma}\sum_{s} d^\pi(s) \sum_{a} \pi_\theta(a|s) \cdot
            Q^{\pi_\theta}(s,a) \nabla_\theta \log \pi_\theta(a | s)  
           && \text{where }d^\pi(s) = (1-\gamma)\sum_{t=0}^{\infty} \gamma^t p_\pi(s_t = s) \\
   &= \frac{1}{1-\gamma}E_{s \sim d^{\pi_\theta}, a \sim \pi_\theta(\cdot \mid s)}
        [Q^{\pi_\theta}(s,a) \nabla_\theta \log \pi_\theta(a \mid s)] \\
   \tag{20}

The final line is the usual statement of the Policy Gradient Theorem.
The derivation introduces a couple of intermediate values for
:math:`\rho_\gamma^\pi` and :math:`d^\pi` which are the **discounted state
visitation frequency** and **normalized discounted state visitation
distribution**, respectively.  We also replaced
:math:`Q_t^{\pi_\theta}(s_t,a_t) = Q^{\pi_\theta}(s_t,a_t)`, which is valid for
a stationary policy with a infinite horizon MDP.  Finally, I've also glossed
over some of the technical details for using an infinite time horizon because
I don't think it's all that important for understanding the main concept.

Having done all that, we actually don't need the full derivation in Equation 20
to derive our Monte Carlo estimator.  We can start with the intermediate line
from Equation 20 to derive our Monte Carlo estimator:

.. math::

   \nabla_\theta J(\theta) &= \sum_{t=0}^\infty E_{\tau\sim p_\theta} [\gamma^t G_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)] \\
   &=E_{\tau\sim p_\theta} [\sum_{t=0}^\infty \gamma^t G_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)] \\
   &\approx \hat{g}_\theta := \sum_{i=1}^N \sum_{t=0}^{T_i} \gamma^t G_t^{(i)} \nabla_\theta \log \pi_\theta(a_t | s_t) \\
   \tag{21}

where :math:`\hat{g}_\theta` is our estimate for the policy gradient from a
trajectory or batch.  The inner expression structure forms the basis of all the
policy gradient methods we present here.


True Objective vs. Surrogate Objective
--------------------------------------

It's very convenient that our true objective in Eq. 16 has such a simple
gradient update *per timestep* shown in Eq. 15/21, rewritten here:

.. math::

   J(\theta) &= E_{\tau \sim p_\theta}[R(\tau)] = \int R(\tau) p_\theta(\tau) d\tau \\
   \hat{g}_\theta &= \sum_{i=1}^N \sum_{t=0}^{T_i} \gamma^t \hat{g}_{\theta,t} \\
   \hat{g}_{\theta,t} &= \Psi_t \nabla_\theta \log \pi_\theta(a_t|s_t) \\
   \tag{22}

Two things to call out in this form.  First, In Eq. 21 we defined the trajectory/batch
form of the gradient.  We're also defining the *per timestep* gradient
:math:`\hat{g}_{\theta,t}` that is computed with respect to a given
state/action.  This is the predominant form we'll be working with throughout
the post.  Second, we conveniently left the :math:`\gamma^t` in the second line
so that we don't have to keep carrying it around when we do our analysis of the 
per timestep gradient.

Once we have the simple gradient expression in Equation 22, we'll often
want to use a "trick" where we can *imagine* that our loss function is actually
just the anti-derivative of this expression assuming a constant :math:`\Psi_t`.
This is usually known as a **surrogate loss** which can be written as:

.. math::

   \mathcal{L} = E[\Psi_t \log \pi_\theta (a_t|s_t)] && \text{Surrogate loss, assuming } \Psi_t \text{ const.} \\
   \tag{23}

Practically, we only ever work with expressions like the gradient update in
Equation 22 so this allows us to modify ("hack"?) the loss more easily.  We'll
use this tactic later on when we modify the gradient without going back to the
policy gradient theorem.  This is also only one type of surrogate loss.  We'll
also see another variant later on as well.

Policy Gradient Estimators and Credit Assignment
------------------------------------------------

As we saw in Equation 21, the policy gradient estimator ends up having two
parts: a credit assignment (:math:`G_t`), and the gradient of the policy in
log space.  Another way to look at this split is that the credit assignment
tells us "how good was this action?" (e.g.  very positive to very negative),
and the gradient tells us which parameters we need to update and in what
proportions.  In later methods, we'll see that the latter shows up in each
method we'll introduce with only changes to the credit assignment.
We'll denote the credit assignment by :math:`\Psi_t` and in later sections
show how it is related to the original Policy Gradient Algorithm.  Repeating
the main equation here:

.. math::

     \hat{g}_{\theta,t} = \Psi_t \nabla_\theta \log \pi_\theta(a_t|s_t) \tag{24}

Table 2 shows some of the general forms of :math:`\Psi_t` and how they affect
bias and variance.  Bias refers to whether our estimator in expectation matches
the true gradient :math:`\nabla_\theta J(\theta)`; variance refers to how noisy
the gradient estimator is around its expected value.  In the next sections,
we'll go through a few popular classes of policy gradient algorithms to discuss
differences in the credit assignment as well as mention other differences in
the algorithm.  All of them can trace their roots back to the Policy Gradient
Theorem.

Here's the mapping to sections so you can follow along:

* `The Policy Gradient Theorem`_, `REINFORCE: Monte Carlo Policy Gradients`_: REINFORCE, REINFORCE with reward to go (row 1, 2)
* `REINFORCE with a Baseline`_: REINFORCE with baseline (row 3)
* `Actor-Critic Temporal-Difference Learning`_: One-step TD advantage estimator (Actor-critic) (row 4)
* `N-step TD and Generalized Advantage Estimation`_: :math:`n`-step TD advantage estimator, Generalized Advantage Estimation (GAE) (row 5, 6)

.. list-table:: **Table 2: Common Policy Gradient Learning Signals and Their Bias-Variance Trade-offs**
   :header-rows: 1
   :widths: 5 30 40 15 15
   :class: rl-table
   :class: table-bordered

   * - 
     - :math:`\Psi_t`
     - Description
     - Variance
     - Bias

   * - 1.
     - :math:`R(\tau) = \sum_{t=0}^{T} \gamma^t r_t`
     - Total trajectory reward (REINFORCE)
     - Very high
     - None

   * - 2.
     - :math:`G_t = \sum_{t'=t}^{T} \gamma^{t'-t} r_{t'}`
     - Future return from :math:`t` (REINFORCE with reward to go)
     - High
     - None

   * - 3.
     - :math:`G_t - b(s_t)`
     - Baselined return (REINFORCE with baseline)
     - Lower with a good baseline
     - None

   * - 4.
     - :math:`r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)`
     - One-step TD advantage estimator (Actor-critic)
     - Typically low
     - Potential

   * - 5.
     - :math:`\hat{A}_t^{(n)} = \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t)`
     - :math:`n`-step TD advantage estimator
     - Tunable with :math:`n`
     - Potential, tunable with :math:`n`

   * - 6.
     - :math:`\hat{A}_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{T-t} (\gamma\lambda)^l \delta_{t+l}^{\hat{V}}`
     - Generalized Advantage Estimation (GAE)
     - Tunable with :math:`\lambda`
     - Potential, tunable with :math:`\lambda`


REINFORCE: Monte Carlo Policy Gradients
=======================================

REINFORCE (REward Increment = Non-negative Factor × Offset Reinforcement ×
Characteristic Eligibility) [Sutton]_ is one of the earliest algorithms that is
a direct instantiation of the Policy Gradient Theorem.  It is shown in
Python-flavoured pseudocode listed in Algorithm 1 which uses the *reward to go*
variation with :math:`\Psi_t = G_t`.  Similarly, we could use the full
return-weighted option with :math:`\Psi_t = R(\tau)` in Algorithm 1 (with a few
modifications).

**Algorithm 1: Basic REINFORCE algorithm with reward to go**

.. code-block:: python

   for(max_iterations):
       episodes = collect_episodes(π_θ)
       dθ = 0
       for episode in episodes:
           G = 0
           for t in T .. 0:
               G = r_t + γ * G
               dθ += γ^t * G * grad(log π_θ(a_t | s_t))

       θ = θ + α * dθ / len(episodes)

Notice that Algorithm 1 collects collects trajectories over the
current policy :math:`\pi_\theta`.  The outer loop is basically run some
episodes, compute gradients, and update the model.  It relies on having full
episodes from the model you are training.  Specifically, you need the full
episode in order to compute :math:`G_t` or :math:`R(\tau)`, and the math
assumes these are sampled from the same policy :math:`\pi_\theta`.  These are
things that we can change in later algorithms.

Since basic REINFORCE is pretty much an instantiation of the Policy Gradient
Theorem, there isn't much more to say about Algorithm 1.  However, one
important variation is described in the next subsection that will also set us
up for more modern methods later in the post.

REINFORCE with a Baseline
-------------------------

Another variation on REINFORCE is using a baseline that is *specifically a
function of only the current state*.  Using :math:`\Psi_t = G_t - b(s_t)` our
gradient update :math:`\hat{g_{\theta}}` becomes:

.. math::
    \hat{g_{\theta,t}} = \big(G_t - b(s_t)\big) \nabla_\theta\log \pi_\theta (a_t|s_t) \tag{24}

The intuition here is that the expectation of the gradient will stay the same
but the variance will be smaller because of the baseline subtraction.  For
example, if on one sample episode we had a rewards to go of :math:`101` with baseline
:math:`100`, and another sample episode of rewards to go of :math:`-99` with baseline
:math:`-100`, we would get the results shown in Table 3.

.. list-table:: **Table 3: Example of Baseline's Effect on Variance**
   :header-rows: 1
   :widths: 20 25 25 25
   :class: table-bordered

   * -
     - Without baseline :math:`G_t`
     - Baseline :math:`b(s_t)`
     - With baseline :math:`G_t - b(s_t)`
   * - Sample 1
     - +101
     - +100
     - +1
   * - Sample 2
     - -99
     - -100
     - +1
   * - Expected Gradient
     - +1
     -
     - +1
   * - Variance
     - 10,000
     -
     - 0

Here we can see the expected gradient is the same with or without the baseline,
but the variance has been dramatically reduced.  Any one gradient update could be far off
from the true expected gradient but on average (i.e., in expectation) it's the
same with a (ideally) small variance.

That last part is important: it's not guaranteed that the baseline will reduce
variance -- it's quite possible that it will increase it if it's not good.  A
common choice for the baseline is an estimate of the value function
:math:`b(s_t) = V\phi(s_t)` that is learned model with parameters :math:`\phi`.  This
is basically the "average forward reward in state :math:`s_t`", which intuitively
seems like a reasonable baseline because it strips out the baseline reward in
that state and just keeps the delta.  This usually allows us to get closer to
estimating the true gradient.

Adding a baseline is not just hand waving though, it does have a theoretical basis.
We'll first show the expected gradient is the same with or without baseline
(i.e., it has no bias), and then show the value function is usually a good
choice for :math:`b(s_t)` but not necessarily minimal.

First, let's take the expectation of our baseline gradient expression from Equation 24:

.. math::

    E_{\tau \sim \pi_\theta}[\hat{g_{\theta,t}}] &= E_{\tau \sim \pi_\theta}[\big(G_t - b(s_t)\big) \nabla_\theta\log \pi_\theta (a_t|s_t)] \\
                &= E_{\tau \sim \pi_\theta}[G_t \nabla_\theta \log \pi_\theta (a_t|s_t)] - E_{s_t,a_t}[b(s_t) \nabla_\theta\log \pi_\theta (a_t|s_t)] \\ \tag{25}

The first term is exactly our sans-baseline rewards to go gradient (which we've
shown in the Policy Gradient Theorem has no bias), so it suffices to show that
the second term is 0.  Note: we switched the expectation from trajectory to
:math:`(s_t,a_t)` in the second term because it only depends on those values,
while the first term depends on future returns :math:`G_t` so it still needs
the trajectory.

Starting from the second term:

.. math::

    E_{s_t,a_t}[b(s_t) \nabla_\theta\log \pi_\theta (a_t|s_t)] &= E_{s_t}\big[E_{a_t \sim \pi_\theta(s_t)}[b(s_t) \nabla_\theta\log \pi_\theta (a_t|s_t)]\big] \\
    &= E_{s_t}\big[\sum_{a_t} b(s_t) \pi_\theta(a_t|s_t) \nabla_\theta\log \pi_\theta (a_t|s_t)\big] \\
    &= E_{s_t}\big[b(s_t) \sum_{a_t} \pi_\theta(a_t|s_t) \nabla_\theta\log \pi_\theta (a_t|s_t)\big] \\
    &= E_{s_t}\big[b(s_t) \sum_{a_t} \nabla_\theta \pi_\theta(a_t|s_t)\big] && \text{log derivative trick} \\
    &= E_{s_t}\big[b(s_t) \nabla_\theta \sum_{a_t} \pi_\theta(a_t|s_t)\big] \\
    &= E_{s_t}\big[b(s_t) \nabla_\theta 1\big] && \pi_\theta \text{ is a probability distribution}\\
    &= E_{s_t}\big[b(s_t) \cdot 0\big] \\
    &= 0 \\
    \tag{26}

Crucially, :math:`b(s_t)` must only depend on the current state :math:`s_t`,
not on the current action :math:`a_t` as shown in Equation 26.  Thus adding
*any* baseline that depends only on the current state does not add any bias
to our estimator.

Next, let's show how the variance of the gradient changes with the baseline.
Recall that since the variance is a scalar, we define the variance of a vector
as the sum of the variances of its components.  Starting there:

.. math::

    Var_{\tau \sim \pi_\theta}(\hat{g_{\theta,t}}) &= E_{\tau \sim \pi_\theta}[\lVert \hat{g_{\theta,t}} \rVert^2] - \lVert E_{\tau \sim \pi_\theta}[\hat{g_{\theta,t}}]] \rVert^2 \\
                  &= E_{\tau \sim \pi_\theta}[\lVert \hat{g_{\theta,t}} \rVert^2] - \lVert E_{s_t,a_t}[G_t \nabla_\theta \log \pi_\theta (a_t|s_t)] \rVert^2 &&& Eq. 25/26 \text{ result}\\
                  &= E_{\tau \sim \pi_\theta}[\lVert \big(G_t - b(s_t)\big) \nabla_\theta\log \pi_\theta (a_t|s_t) \rVert^2] - \lVert E_{\tau \sim \pi_\theta}[G_t \nabla_\theta \log \pi_\theta (a_t|s_t)] \rVert^2 &&& Eq. 24 \\
        \tag{27}

We can see that only the first term changes with the baseline after using the
result of Equation 25/26 so we can drop it from this baseline analysis below.

To start we're going to find the optimal baseline and analyze its behavior.
However since the baseline is a function this can potentially complicate the
analysis.  To simplify things, we'll instead make the impractical assumption
that the baseline is unrestricted and can have a different constant value
:math:`b(s_t) := c_{s_t}` at each possible state.  Since each value is
independent, we can do our analysis over :math:`c_{s_t}`.  Putting it all together:

.. math::
   b^* &= \operatorname*{arg\,min}_{b} Var_{\tau \sim \pi_\theta}(\hat{g_{\theta,t}}) \\
   &= \operatorname*{arg\,min}_{b} E_{\tau \sim \pi_\theta}[\lVert \hat{g_{\theta,t}} \rVert^2] && Eq. 27\\
   &= \operatorname*{arg\,min}_{b} E_{s_t}\big[E_{\tau \sim \pi_\theta}[\big(G_t - b(s_t)\big)^2 \lVert \nabla_\theta\log \pi_\theta (a_t|s_t) \rVert^2|s_t]\big]  && \text{condition on } s_t\\
   &= \operatorname*{arg\,min}_{c} E_{s_t}\big[E_{\tau \sim \pi_\theta}[\big(G_t - c\big)^2 \lVert \nabla_\theta\log \pi_\theta (a_t|s_t) \rVert^2|s_t]\big]  && b(s_t) \text{ scalar assumption}\\
   &= E_{s_t}\big[ \operatorname*{arg\,min}_{c} E_{\tau \sim \pi_\theta}[\big(G_t - c\big)^2 \lVert z \rVert^2|s_t]\big]  && \text{relabel for convenience}\\
   \tag{28}

Now to optimize we can just take the partial derivative from the inner expression of
Equation 28 with respect to :math:`c` and set it to :math:`0`.  This works
because :math:`c` is a scalar so we :

.. math::

    \frac{\partial}{\partial c} E[\big(G_t - c\big)^2 \lVert z \rVert^2 | s_t] &= 0 \\
    -2E[\big(G_t - c\big) \lVert z \rVert^2] | s_t] &= 0 \\
    E[G_t \lVert z \rVert^2 | s_t] - cE[\lVert z \rVert^2 | s_t] &= 0 \\
    c &:= b(s_t) = \frac{E[G_t \lVert z \rVert^2 | s_t]]}{E[\lVert z \rVert^2 | s_t] } \\
    b(s_t)&= \frac{E[G_t|s_t]E[\lVert z \rVert^2|s_t] + Cov(G_t, z)}{E[\lVert z \rVert^2|s_t] } && \text{covariance identity}\\
    b(s_t)&= V(s_t) + \frac{Cov(G_t, z)}{E[\lVert z \rVert^2|s_t] } && \text{Eq. 11}\\
    \tag{29}

From Equation 29, we can see that the if the covariance is small than we should
be close to optimality.  Intuitively, this can happen when our future returns and
policy score (:math:`z`) aren't correlated but this can't be guaranteed in
practice.

One technical point to note is that the argument depends on :math:`b(s_t)` being
independent of the current actions :math:`a_t` -- this also means statistically
they need to be independent.  You can violate this situation if both the
gradient update :math:`\hat{g_{\theta,t}}` and :math:`V(s_t)` are trained from the exact
same episode data.  This will make :math:`\hat{g_{\theta,t}}` and :math:`V(s_t)`
statistically dependent, which violates our assumption.  The easy way to solve
for this is to update :math:`V(s_t)` at the *end* of the outer loop so that is
it only used for the *next* policy with a fresh batch of episode data generated
from a different policy as we'll see below.

Algorithm 2 shows the REINFORCE algorithm with a value baseline.  In this
variant, we fit a separate model for :math:`V_\phi(s)`, parameterized by
:math:`\phi`, and only update it *after* all the gradients have been computed.

**Algorithm 2: REINFORCE algorithm with a value baseline**

.. code-block:: python

   for(max_iterations):
       episodes = collect_episodes(π_θ)

       # Calculate gradients using the existing value network
       dθ = 0
       dφ = 0

       for episode in episodes:
           G = 0
           for t in T-1 .. 0:
               G = r_t + γ * G
               A = G - V_φ(s_t)

               dθ += γ^t * A * grad_θ(log π_θ(a_t | s_t))
               dφ += A * grad_φ(V_φ(s_t))

       # Update only after all gradients are calculated
       θ = θ + α * dθ / len(episodes)
       φ = φ + β * dφ / len(episodes)

Something that we didn't explicitly mention for our estimated value function is
that its prediction residual is simply :math:`G_t - V_\phi(s_t)` ("observed reward -
estimated reward").  Thus, if we use a scaled MSE loss function
:math:`L(\phi)=\frac{1}{2}(G_t - V_\phi(s_t))^2`, we get back our residual error
expression in the gradient update:

.. math::

    \hat{g_{\phi, t}} = (G_t - b(s_t)) \nabla_\phi V_\phi(s_t) \tag{30}

Another way to think about this prediction residual is as the Monte Carlo advantage
estimator :math:`\hat{A}^{MC}` how much better or worse the current choice
action/state in this sample (:math:`G_t`) vs. average estimate for this state
(:math:`V_\phi(s_t)`).  The advantage is used in both gradient updates for
Algorithm 2.  This will come up again in the next section.

Actor-Critic
============

One of the main drawbacks of REINFORCE is that you to wait until the end of an
episode in order to update the model.  If your environment takes a long time to
simulate (e.g., a physical system) or even one that doesn't have a specific
ending (e.g., long horizon repeated interactions with a customer), REINFORCE is
not ideal.  Additionally, REINFORCE (even with baselines) still has one source
of variance can further be reduced as we shall see.

Actor-critic reinforcement learning techniques are a broad family of algorithms
that have two components: the policy network (**"actor"**) that selects the
next action, and the value network (**"critic"**) that helps evaluate the
policy.  The keen observer will notice that REINFORCE with a value baselines fit
this definition precisely.  While true, actor-critic techniques are
generally expected to also allow incremental updates that do not require a full
episode to be completed.  This last bit is enabled by Temporal-Difference (TD)
Learning and some extensions of it, which we'll be covering in this section.

Actor-Critic Temporal-Difference Learning
-----------------------------------------

Let's start by looking at REINFORCE with a value baseline from Equation 24.
We'll relabel :math:`G_t - V_\phi(s_t)` as :math:`\hat{A_t^{MC}}` to represent
the Monte Carlo (fancy word for estimated from samples) estimate of the advantage:

.. math::
    \hat{g_{\phi,t}^{MC}} &= \big(G_t - V_\phi(s_t)\big) \nabla_\theta\log \pi_\theta (a_t|s_t) \\
                      &= \hat{A}_t^{MC} \nabla_\theta\log \pi_\theta (a_t|s_t) \\
    \tag{31}

The first thing to notice is the fact that we use :math:`G_t` means that we
need to wait until an entire episode finishes so that we can compute all the
discounted rewards.  The other thing to notice is that the rewards
:math:`r_{t'>t}` for a *single* sample episode can be noisy.  The actions
that our *current* episode takes after :math:`t` could be way off from optimal
(maybe because it's early in training or some random event happens) and thus
produce a noisy reward signal.

These two limitations lead us to replacing the noisy future observed
returns in :math:`G_t` with an average estimate of them instead.  Luckily, we
have a function that does that already: our value function
:math:`V_\phi(s_{t+1})`!  This follows directly from our definition of
advantage in Equation 14 leading us to the one-step **temporal-difference**
(TD) learning :math:`\hat{A}_t^{TD}` advantage estimator:

.. math::

   A(s_t,a_t) &= Q(s_t, a_t) - V^\pi(s_t) \\
              &= E[r_t + \gamma V^\pi(s_{t+1}) | s_t,a_t] - V^\pi(s) && \text{By def'n} \\
              &= E[G_t | s_t,a_t] - V^\pi(s) && \text{From REINFORCE alg.} \tag{32}\\
   \hat{A}_t^{TD}  &= \hat{G_t} - V_\phi(s)  \\
                   &= r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s) \tag{33} 

This step of replacing future returns :math:`G_t` with an estimate (i.e., :math:`\hat{G_t} = r_t + \gamma V_\phi(s_t)`)
is called **boostrapping** (NOT to be confused with 
`statistical bootstrapping <https://en.wikipedia.org/wiki/Bootstrapping_(statistics)>`__; totally
different concept).  Also notice that we generally don't have the exact value function :math:`V^\pi`
and instead use an learned approximation :math:`V_\phi`, which we will discuss more about below.
Now with this new advantage estimator, we can directly plug it into our credit
assignment framework :math:`\Psi_t = \hat{A}_t^{TD}` and have our gradient
update be:

.. math::

    \hat{g_{\phi,t}^{TD}} = \hat{A}_t^{TD} \nabla_\theta\log \pi_\theta (a_t|s_t) \tag{34}

Notice a few key things about this update.  First, we solved the noisy future return
problem because we no longer rely on a specific observed episode's reward
(:math:`G_t`) to assign credit, instead we use our value function
(:math:`V(s)`) to estimate the average reward from future states.  This
obviously depends on having a good value function, but generally works well in
this context.  Second, since we got rid of our dependency on observed future
returns, we can incrementally update the model without having to finish an
entire episode.  We can even run things in parallel, which we'll briefly mention later.
Lastly, this is not a big departure from REINFORCE with baselines.  All we're
doing is basically replacing the future returns :math:`G_t` with the current
reward and the value function.  The updates remain essentially the same.

This update isn't without trade-offs though.  It usually will reduce the
variance, but will introduce some bias.  We know from Equation 25/26 that using
future returns with a baseline does not introduce any bias to the gradient
update:

.. math::

    E[G_t \nabla_\theta\log \pi_\theta (a_t|s_t)]
    &= E[(G_t - V_\phi(s_t))\nabla_\theta\log \pi_\theta (a_t|s_t)] \\
    &= E[\hat{A}_t^{MC} \nabla_\theta\log \pi_\theta (a_t|s_t)] \\
                            \tag{35}

REINFORCE satisfies the equality because we're estimating :math:`Q^\pi` with
:math:`G_t`, which results in no bias and similarly with adding the value
baseline (note: this is only true in expectation, any individual gradient
update will likely be different).
Now instead of using using :math:`G_t`, let's start with our bootstrapping from
Equation 33 and analyze how it related to Equation 35:

.. math::
    E[\hat{A}_t^{TD} \nabla_\theta\log \pi_\theta (a_t|s_t)] &= E[\big(r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)\big)\nabla_\theta\log \pi_\theta (a_t|s_t)]  && \text{Eq. 33} \\
                            &= E[\big(r_t + \gamma V^\pi(s_{t+1}) + \gamma\epsilon(s_{t+1}) - V_\phi(s_t)\big)\nabla_\theta\log \pi_\theta (a_t|s_t)]  && \epsilon(s) := V_\phi(s) - V^\pi(s) \\
                            &= E[\big(r_t + \gamma V^\pi(s_{t+1}) - V_\phi(s_t)\big)\nabla_\theta\log \pi_\theta (a_t|s_t)]  
                               + \gamma E[\epsilon(s_{t+1})\nabla_\theta\log \pi_\theta (a_t|s_t)] \\
                            &= E[\big(Q^\pi(s_t,a_t) - V_\phi(s_t)\big)\nabla_\theta\log \pi_\theta (a_t|s_t)]  
                               + \gamma E[\epsilon(s_{t+1})\nabla_\theta\log \pi_\theta (a_t|s_t)] && \text{By definition}\\ 
                            &= E[\big(G_t - V_\phi(s_t)\big)\nabla_\theta\log \pi_\theta (a_t|s_t)]  
                               + \gamma E[\epsilon(s_{t+1})\nabla_\theta\log \pi_\theta (a_t|s_t)] && \text{Eq. 12} \\ 
                            &= E[G_t \nabla_\theta\log \pi_\theta (a_t|s_t)] + \gamma E[\epsilon(s_{t+1})\nabla_\theta\log \pi_\theta (a_t|s_t)] && \text{Eq. 35}\\
                            \tag{36}

We introduced an error function :math:`\epsilon(s)` to denote how far our
approximation is from the exact value function.  Notice that our baseline can
still use our approximation :math:`V_\phi` since baselines (that are only dependent on current state)
do not add bias. 

From Equation 36, we can see our gradient update is biased by :math:`\gamma
E[\epsilon(s_{t+1})\nabla_\theta\log \pi_\theta (a_t|s_t)]` from the exact one.
In practice, the trade-off of having lower variance per update and being able
to update more frequently more than compensates for this bias.

Algorithm 3 shows some pseudo-code for actor-critic with one-step temporal
difference learning.  We can see that it's very similar to Algorithm 2 REINFORCE
with a value baseline.  The main difference is the we're using bootstrapping
so we can update more frequently even before an episode ends.

**Algorithm 3: Actor-Critic with One-Step Temporal Difference**

.. code-block:: python

   for(max_iterations):
    # Collect n_steps, continuing unfinished episodes
    batch = collect_steps(π_θ, n_steps)

    dθ = 0
    dφ = 0

    for (s_t, a_t, r_t, s_next, terminated, t) in batch:
        V_next = 0 if terminated else V_φ(s_next)   
        A = r_t + γ * V_next - V_φ(s_t)   # Advantage estimator
                                          # using bootstrapping

        dθ += γ^t * A * grad_θ(log π_θ(a_t | s_t))
        dφ += A * grad_φ(V_φ(s_t))

    θ = θ + α * dθ / len(batch)
    φ = φ + β * dφ / len(batch)


N-step TD and Generalized Advantage Estimation
----------------------------------------------

In the previous subsection we used *one-step* TD learning in Equation 33, which
uses one observed reward from :math:`t` in addition to a discounted value function for
future returns.  In contrast, our Monte Carlo return from REINFORCE uses
all the observed future rewards.  We can do something in between using a **n-step
temporal-difference** (TD) learning:

.. math::

   \hat{G}^{(1)}_t &= r_t + \gamma V_\phi(s_{t+1}) && \text{one-step TD}\\
   \hat{G}^{(2)}_t &= r_t + \gamma r_{t+1} + \gamma^2 V_\phi(s_{t+2}) && \text{two-step TD} \\
   \ldots \\
   \hat{G}^{(n)}_t &= \sum_{k=0}^{n-1}\gamma^k r_{t+k} + \gamma^n V_\phi(s_{t+n}) && \text{n-step TD}\\
   \tag{37}

This naturally leads to an updated advantage estimator

.. math::

   \hat{A}_t^{TD(n)}  &= \hat{G}^{(n)}_t - V_\phi(s)  \\
                      &= \sum_{k=0}^{n-1}\gamma^k r_{t+k} + \gamma^n V_\phi(s_{t+n}) 
                         - V_\phi(s) \\
    \tag{38} 

The trade-off is similar to the one-step.  Instead of just bootstrapping after one step,
we wait for :math:`n` reward observations in a trace, and then compute the
policy gradient above.  Smaller :math:`n` typically lowers the variance (similar
to one-step TD learning) but causes higher bias, while larger :math:`n` has larger
variance but lower bias (similar to REINFORCE).

One challenge working with n-step TD learning is picking an :math:`n`.  We can instead
have a smoother interpolation using **Generalized Advantage Estimation (GAE)**,
which combines advantage estimates over multiple horizons.  Recall our one-step
TD advantage estimate at time :math:`t`, introducing :math:`\delta_t` 
(the one-step "advantage error") notation for convenience:

.. math::

   \delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t) \tag{39}

This is an estimate for a single point in time :math:`t`.  We can combine this
type of estimate for multiple horizons for however many observations we have as:

.. math::

   \hat{A}_t^{GAE} = \delta_t + \gamma\lambda\delta_{t+1} + (\gamma\lambda)^2\delta_{t+2} +\ldots \tag{40}

Here we discount each of the TD error estimates using :math:`\gamma` as usual, but have
an extra hyper parameter :math:`\lambda` to control interpolation between the
two extremes.  :math:`\lambda=0` is equivalent to one-step TD learning while
:math:`\lambda=1` is equivalent to the full episode return from REINFORCE.  To
see the latter equivalence, notice that the :math:`V_\phi(s_t)` terms cancel
out.  Similar to one-step and n-step TD learning, the bias arises from an
estimated :math:`V_\phi(s)` in the :math:`\hat{G}_t^(n)` term.  With exact
value functions, this would be unbiased.

GAE allows a smoother interpolation and a more practical way to leverage TD
learning without having to select a specific :math:`n`.  Algorithm 4 shows the
pseudo-code for GAE.  A few things to notice:

1. The overall form is similar to the one-step TD algorithm except we process
   the transitions backwards in time to make things efficient similar to
   Algorithm 2.
2. Similar to Algorithm 2, we also take a gradient update for each partial
   time-step in the inner loop: :math:`[1,n], [2,n], \ldots,[n,n]`.  Although
   the updates are correlated, they give new information about each state
   from each new :math:`\nabla \log \pi_\theta (a_t|s_t)`.
3. The value update is derived in the same way as Equation 30, which just
   turns out to be the advantage update :math:`\hat{A}_t^{GAE}` in front
   of the value function gradient.

Other than that, it's a relatively straight forward extension of the previous
algorithms.  In practice, this form is used more often than the previous ones
for the advantages mentioned above.

**Algorithm 4: Actor-Critic with Generalized Advantage Estimation (GAE)**

.. code-block:: python

    for(max_iterations):
        # Collect n_steps, continuing unfinished episodes
        batch = collect_steps(π_θ, n_steps)
    
        dθ = 0
        dφ = 0
        gae = 0
    
        # Process transitions backwards in time
        for (s_t, a_t, r_t, s_next, terminated, t) in reversed(batch):
            V_next = 0 if terminated else V_φ(s_next)
            δ = r_t + γ * V_next - V_φ(s_t)
    
            # GAE advantage estimator
            gae = δ + γ * λ * (0 if terminated else gae)
    
            dθ += γ^t * gae * grad_θ(log π_θ(a_t | s_t))
            dφ += gae * grad_φ(V_φ(s_t))
    
        θ = θ + α * dθ / len(batch)
        φ = φ + β * dφ / len(batch)


Entropy Regularization
----------------------

So far our loss function has been singularly focused on optimizing our policy
based on our observed data.  However our observed data depends on our current
policy interacting with an environment.  Early on in the training process,
noisy environments or advantage estimates may cause our policy to prematurely
settle into a local minimum.  In these cases, our policy keeps favoring high
probability actions it knows about and doesn't discover potentially new states
that may lead to a more optimal policy.  To encourage exploration, we can 
add an entropy regularization term to encourage exploration.  For a refresher on
entropy, see my previous post on `maximum entropy distributions
<link://slug/maximum-entropy-distributions>`__.

Our policy defines a probability distribution over the action space (in a given
state), thus the entropy can be defined as:

.. math::

   H(\pi_\theta(\cdot|s)) = -\sum_{a\in \mathcal{A}} \pi_\theta(a|s)\log \pi_\theta(a|s) \tag{41}

A couple quick facts about entropy in this context.  For a discrete
distribution (like our policy), maximum entropy occurs with a uniform
distribution with value :math:`\log K` for a :math:`K` choice action space
(plug in :math:`\frac{1}{K}` into Eq. 41).  Equivalently, maximizing entropy is
equivalent to minimizing KL divergence from the uniform distribution :math:`U`
(see my previous post for a more detailed treatment of `KL divergence <link://slug/variational-bayes-and-the-mean-field-approximation/>`__):

.. math::

   D_{KL}(\pi || U) &= \sum_{a\in \mathcal{A}} \pi \log(\frac{\pi}{U}) \\
                    &= \sum_{a\in \mathcal{A}} \pi \log(\pi) 
                       - \sum_{a\in \mathcal{A}} \pi \log(U) \\
                    &= -H(\pi)
                       - \sum_{a\in \mathcal{A}} \pi \log(\frac{1}{K}) && \text{uniform distribution} \\
                    &= -H(\pi) - \log(\frac{1}{K}) && \pi \text{ is a probability distribution} \\
                    &= \log(K) - H(\pi) \\
                    \tag{42}

Thus, our entropy regularizer is equivalent to biasing our loss towards the
uniform distribution (hence exploring new states).  

So now we can work this regularizer into our policy gradient with our
**surrogate loss** from Equation 23.  This is convenient since practically we
only work with expressions in this policy gradient form.  With this surrogate
loss function, we can easily add the entropy regularizer like so:

.. math::

   \mathcal{L}(\theta) &= E[\hat{A}_t \log \pi_\theta (a_t|s_t) + \beta H(\pi_\theta(\cdot|s_t)] \\ 
   \nabla_\theta\mathcal{L}(\theta) &= E[\hat{A}_t \nabla_\theta\log \pi_\theta (a_t|s_t) + \beta \nabla_\theta H(\pi_\theta(\cdot|s_t)] \\
   \tag{43}

Here :math:`\beta` is a hyperparameter that controls the strength of regularization, and
as previously discussed :math:`\hat{A}_t` is treated as a constant.

Next, let's look at the second term in Equation 43 and expand the gradient of the entropy regularizer:

.. math::

    \nabla_\theta H(\pi_\theta) &= -\nabla_\theta \sum_{a} \pi_\theta \log\pi_\theta(a) \\
                  &= -\sum_{a} (\nabla_\theta \pi_\theta) (\log\pi_\theta(a) + 1) && \text{product rule}\\
                  &= -\sum_{a} (\nabla_\theta \pi_\theta) \log\pi_\theta(a) -\nabla_\theta \sum_{a} \pi_\theta  \\
                  &= -\sum_{a} (\nabla_\theta \pi_\theta) \log\pi_\theta(a) && \pi_\theta \text{ is a probability dist.} \\
                  &= -\sum_{a}  \log\pi_\theta(a) \nabla_\theta \pi_\theta \\
                  &= -\sum_{a}  \log\pi_\theta(a) \pi_\theta \nabla_\theta \log \pi_\theta && \text{log derivative trick}\\
                  &= -E[\log\pi_\theta(a) \nabla_\theta \log \pi_\theta] \\
    \tag{44}

which has a familiar form that looks like our policy gradient.  Plugging this into Equation 43, we get a simplified expression:

.. math::

   \nabla_\theta \mathcal{L}(\theta) &= E[\hat{A}_t \nabla_\theta\log \pi_\theta (a_t|s_t) + \beta \nabla_\theta H(\pi_\theta(\cdot|s_t)] \\
                           &= E[(\hat{A}_t - \beta\log \pi_\theta(a_t|s_t))\nabla_\theta\log \pi_\theta (a_t|s_t)] \\
   \tag{45}

From this point of view, our entropy term regularizes our advantage credit
assignment.  When :math:`\pi_\theta(a|s)` is large, the term is small and
negligible; when :math:`\pi_\theta(a|s)` is small, the term gets bigger and
gives a bonus to the advantage.  Thus we push the policy towards low
probability actions, effectively towards a uniform distribution.

:math:`\beta=0.01` is a common starting point for the entropy hyperparameter
although it very much depends on the problem.  Since it affects the advantage,
you should scale it for the desired effect.


A2C (Advantage Actor-Critic)
----------------------------

One final topic on actor-critic is a modification called Advantage Actor Critic
(A2C).  The major change from existing algorithms is that episodes are
collected in parallel.  Many implementations will use n-step TD learning or
GAE with entropy regularization.  

Algorithm 5 shows pseudo-code for A2C.  It should look familiar except the
data collection and gradient computations are done in parallel.  It also adds
in entropy regularization.  The main benefit is that you can practically run
multiple independent environments, which can reduce the variance by averaging
out the gradient updates.

The last thing I'll mention is that A2C came after the original algorithm
Asynchronous Advantage Actor Critic (A3C) with the main difference is that A3C
used asynchronous gradient updates.  Asynchronous updates generally seem to
be not worth the added complexity because worker threads start to have
inconsistent policies and stale gradients.  It appears A2C has superseded it
for the most part.

**Algorithm 5: Advantage Actor-Critic with GAE**

.. code-block:: python

    for(max_iterations):
        # Collect experience from parallel environments
        batches = parallel_collect_steps(π_θ, n_envs, n_steps)

        # Compute gradients independently in parallel
        parallel for i, batch in enumerate(batches):
            dθ[i] = 0
            dφ[i] = 0
            gae = 0

            for (s_t, a_t, r_t, s_next, terminated, t) in reversed(batch):
                V_next = 0 if terminated else V_φ(s_next)
                δ = r_t + γ * V_next - V_φ(s_t)

                # GAE advantage estimator
                gae = δ + γ * λ * (0 if terminated else gae)

                # Entropy-regularized actor gradient
                log_p = log π_θ(a_t | s_t)
                dθ[i] += γ^t * (gae - β_H * log_p) * grad_θ(log_p)
                dφ[i] += gae * grad_φ(V_φ(s_t))

        # Synchronize and aggregate gradients
        θ = θ + α * sum(dθ) / (n_envs * n_steps)
        φ = φ + β * sum(dφ) / (n_envs * n_steps)


Proximal Policy Optimization (PPO)
==================================

The previous sections have mainly focused on the gradient estimator with
changes to the basic REINFORCE policy gradient to improve the bias / variance
trade-off.  We also briefly touched upon improved computation efficiency with
A2C by parallelizing things to improve computational efficiency.  One area that
so far have not talked about is *sample efficiency*.

You'll notice that in each of the algorithms above, we basically throw away
collected episode data right after we use it so that the data used matches the
policy it was generated from.  This is the crux of these on-policy methods
we've been discussing.  However, we can use these policy gradients algorithms
to re-use *some* of the data without moving to full blown off-policy methods.

This section will discuss a modification to the optimization of policy gradient
algorithms called **Proximal Policy Optimization (PPO)** that can improve sample
efficiency.  The context is that we are able to gather online batches from the
current policy but they are relatively expensive to do (e.g.  robotics,
expensive simultations, LLMs), but we would like to be able to re-use *some*
data.  We can use any of the previously presented topics with PPO like
actor-critic GAE and A2C, which is a popular combination to use together.

.. admonition:: Trust Region Policy Optimization (TRPO) and PPO-Penalty

    PPO has its roots in `Trust Region Policy Optimization (TRPO)
    <https://spinningup.openai.com/en/latest/algorithms/trpo.html>`__ methods
    that aimed to develop methods for on-policy algorithms to constrain how
    large an update you should make to a policy.  These methods were less
    practical because they relied on solving (or approximating) second order
    optimization problems.   This led to `PPO-penalty
    <https://spinningup.openai.com/en/latest/algorithms/ppo.html>`__ that built
    upon that changing the hard constraint into a soft one that could be added
    to the loss function, which could be used directly in gradient based
    learning algorithms.  Empirically, it seems that both of these have be
    superseded be PPO-clip because it performs better.  Also, the former two
    methods have a lot of math that are only loosely connected with PPO-clip so
    I think it's fine to omit them for this treatment.
    
We'll be focusing on the PPO-clip variant of PPO because that seems to be the most
popular variant.  The main objective we're trying to achieve is that for each batch
of data we gather, we want to use that batch *multiple times* to update our policy.
On a theoretical level, our policy gradient algorithms only let us update our
policy based on data from the policy that generated the data.  On a practical
level, if we re-use the batch data too much, we potentially could destroy the
performance our of policy by making update that stray too far from our current
policy.  The idea then is to "clip" the gradient in a smart way to ensure that
we don't stray too far away from our current policy.  Let's make this more
concrete.

Performance Difference Lemma
----------------------------

First, we'll need to define a *new* surrogate objective that will help set up
PPO (as well as TRPO, which we don't cover here).  Since we want to reuse a
batch of data multiple times, we need to look at the difference between our
objective with a new policy :math:`\pi':=\pi_\theta'` (that we're learning) vs.
old policy :math:`\pi=\pi_{\theta_{old}}` (that we sampled data from).  This
leads us to the **performance difference lemma** is usually stated as:

.. math::

    J(\pi') - J(\pi) =  \frac{1}{1-\gamma}E_{s\sim d^{\pi'}, a\sim \pi'}\big[A^\pi(s,a)\big] \tag{46}
   
It is not at all obvious how this lemma came about.  So let's derive it!
Starting with the LHS and our exact objective:

.. math::

    J(\pi') - J(\pi) = 
        E_{\tau\sim p_{\pi'}}\big[ \sum_{t=0}^\infty \gamma^t r_{t} \big] 
      - E_{\tau\sim p_{\pi}}\big[ \sum_{t=0}^\infty \gamma^t r_{t} \big] \\
        \tag{47}

Here the complication is that we're taking two expectations over different
distributions.  So we'll break it down into smaller pieces.  Let's imagine we
follow the new policy :math:`\pi'` for :math:`t` steps, and then follow the old
policy afterwards.  We can write the incremental performance difference as:

.. math::

   J_{t+1} - J{t} &= \gamma^t E_{\tau\sim p_{\pi'}}\big[Q^\pi(s_t, a_t) - V^\pi(s_t)\big] \\
    &= \gamma^t E_{\tau\sim p_{\pi'}}\big[A^\pi(s_t, a_t)\big] \\ 
    \tag{48}

where :math:`s_t` and :math:`a_t` are arrived at according to our new policy
:math:`\pi'`.  Equation 48 says that the incremental benefit for step
:math:`t` is the expected value of taking the new policy's action (:math:`a_t`)
in state :math:`s_t`, and then following the old policy afterwards
(:math:`Q^\pi(s_t,a_t)`) minus the expected benefit from the current state
(:math:`V^\pi(s_t)`) i.e., the advantage of taking action :math:`a_t` in state
:math:`s_t`.  The expectation is over the new policy because we're using it
to get to :math:`s_t, a_t`, at which point we're then using the old policy's
:math:`Q` and value functions.

Remember, this is just for time :math:`t`, so we can sum up all the advantages across time steps as:

.. math::

    J(\pi') - J(\pi) &= \sum_{t=0}^\infty (J_{t+1} - J_t) \\
                     &= \sum_{t=0}^\infty \gamma^t E_{\tau\sim p_{\pi'}}\big[A^\pi(s_t, a_t)\big] &&& \text{Eq.} 48\\ 
                     &= E_{\tau\sim p_{\pi'}}\big[\sum_{t=0}^\infty \gamma^t A^\pi(s_t, a_t)\big] \\ 
                     \tag{49}

Equation 49 is one of the forms of the performance difference lemma. Here we
see why our expectation is over the new policy but we use the old policy's
advantage function.  In this derivation, it stems from the fact that we're
summing the performance difference at each time step of switching from the old
policy to the new policy.  Alternatively, you can also derive Equation 49
directly using the objective definitions and some manipulation.  I'll leave
that as an exercise (or for your LLM solve).

The expectation in Equation 49 is still with respect to the entire trace so
we're going to have to expand and simplify just like we did for the policy
gradient theorem:

.. math::

    J(\pi') - J(\pi) &= E_{\tau\sim p_{\pi'}}\big[\sum_{t=0}^\infty \gamma^t A^\pi(s_t, a_t)\big] \\ 
        &= \sum_{t=0}^\infty \gamma^t \sum_s P^{\pi'}_t(s) \sum_a \pi'(a|s) A^\pi(s_t, a_t) \\
        &= \sum_s \big(\sum_{t=0}^\infty \gamma^t P^{\pi'}_t(s)\big) \sum_a \pi'(a|s) A^\pi(s_t, a_t) \\
        &= \sum_s \big(\frac{d^{\pi'(s)}}{1-\gamma}\big)\sum_a \pi'(a|s) A^\pi(s_t, a_t) && \text{Def'n of normalized discounted state visitation distribution}\\
        &= \frac{1}{1-\gamma}\sum_s E_{s\sim d^{\pi'}, a\sim\pi'(\cdot|s)}[A^\pi(s_t, a_t)] \\
                     \tag{50}

Similar to the policy gradient theorem, we used the definition of the
normalized discounted state visitation distribution :math:`d^{\pi'(s)}` to
arrive at the standard form for the performance difference lemma.
The whole point of showing this lemma is that we're going to define a new
surrogate objective that *approximately* maximizes this quantity, ensuring
that our new policy is as close to optimal as we can.

Conservative Policy Iteration (CPI) Surrogate Objective
-------------------------------------------------------

The keen observer will notice that we can't use the performance difference
lemma directly as a objective function.  Writing down what we would ideally like
to maximize as our objective:

.. math::

   \max_{\theta} \frac{1}{1-\gamma}\sum_s E_{s\sim d^{\pi_{new}}, a\sim\pi_{new}(\cdot|s)}[A^{\pi_{old}}(s_t, a_t)] \tag{51}

The first issue is that the expectation samples states from the *new policy* -- 
the whole point of PPO is to re-use sampled data from the *old policy*.  So
this is the first approximation we're going to use: we'll assume the 
normalized discounted state visitation distribution of the old policy is similar to the new one:

.. math::

   d^{\pi_{new}} \approx d^{\pi_{old}} \tag{52}

The second issue is that the actions are still drawn from new policy, which
again we don't have yet.  This we can fix exactly with
`importance sampling <https://en.wikipedia.org/wiki/Importance_sampling>`__.
Putting these two together, we get:

.. math::

   J(\pi_{new}) - J(\pi) &= \frac{1}{1-\gamma}\sum_s E_{s\sim d^{\pi_{new}}, a\sim\pi_{new}(\cdot|s)}[A^{\pi_{old}}(s_t, a_t)] \\
   &\approx \frac{1}{1-\gamma}\sum_s E_{s\sim d^{\pi_{old}}, a\sim\pi_{new}(\cdot|s)}[A^{\pi_{old}}(s_t, a_t)] && \text{Assumption from Eq.} 52 \\
   &= \frac{1}{1-\gamma}\sum_s E_{s\sim d^{\pi_{old}}}\big[\sum_a \pi_{new}(a|s)A^{\pi_{old}}(s_t, a_t)\big] \\
   &= \frac{1}{1-\gamma}\sum_s E_{s\sim d^{\pi_{old}}}\big[
        \sum_a \pi_{old}(a|s) \frac{\pi_{new}(a|s)}{\pi_{old}(a|s)}A^{\pi_{old}}(s_t, a_t)
    \big] \\
   &= \frac{1}{1-\gamma}\sum_s E_{s\sim d^{\pi_{old}}, a\sim\pi_{old}(\cdot|s)}\big[
        \frac{\pi_{new}(a|s)}{\pi_{old}(a|s)}A^{\pi_{old}}(s_t, a_t)
    \big] \\
   \tag{53}

With all those modifications, we can take Equation 53, use our estimated
advantage and drop the constant factor to get our new surrogate loss:

.. math::

   \mathcal{L^{CPI}} = E[\frac{\pi_{new}(a|s)}{\pi_{old}(a|s)}\hat{A}_t^{old}] \tag{53}

This surrogate loss is sometimes called the **Conservative Policy
Iteration** (CPI) surrogate loss.

PPO-Clip
--------

To arrive at the PPO-Clip algorithm, we'll start with the CPI loss from
Equation 53, but label the importance sampling ratio as :math:`\rho_t(\theta)` (not to be confused with :math:`\rho_\gamma^\pi(s)`):

.. math::

   \mathcal{L^{CPI}} &= E[\frac{\pi_{new}(a|s)}{\pi_{old}(a|s)}\hat{A}_t^{old}]  \\
        &= E[\rho_t(\theta) \hat{A}_t^{old}] && \text{where } 
   \rho_t(\theta) = \frac{\pi_{new}(a|s)}{\pi_{old}(a|s)} \\
   \tag{54}

As we saw before, this attempts to maximize the improvement from the new policy
we're learning over the old one using sampled data from the old policy.  The
key assumption though is that the new policy is similar to the old policy.
This is the motivation for PPO-clip: don't let the current policy stray too far
away the current one.

The main idea is that we'll modify :math:`\mathcal{L^{CPI}}` such that a
favorable update for a given action (for a given sample) gets "clipped" so it
doesn't change our policy too much.  Conversely, an unfavorable action passes
through our CPI gradient update because we want to fully correct any poor
behaviors of the new policy.  This is most clearly laid out in Table 4, which
shows the different cases for each of the factors of Eq. 54.  Note that
PPO-clip doesn't have a formal mathematical basis but seems to work out well in
practice.

.. list-table:: **Table 4: How PPO-Clip handles changes in action probability**
   :header-rows: 1
   :stub-columns: 1
   :widths: 20 40 40
   :class: table-bordered

   * - Advantage
     - :math:`\rho_t < 1 - \epsilon`
     - :math:`\rho_t > 1 + \epsilon`
   * - :math:`\hat{A}_t > 0`
     - **Unfavorable.** A good action becomes less likely.
       Use the original penalty without any clipping.
     - **Favorable.** A good action becomes more likely.
       We wish to clip how much the new policy's increases this good action by
       :math:`(1 + \epsilon)\hat{A}_t`.
   * - :math:`\hat{A}_t < 0`
     - **Favorable.** A bad action becomes less likely.
       We want to clip how much the new policy downweights this bad action by
       :math:`(1 - \epsilon)\hat{A}_t`.
     - **Unfavorable.** A bad action becomes more likely.
       Use the original penalty without any clipping.

Putting this all together, we can come up for an expression for the PPO-clip
loss as:

.. math::

   \mathcal{L}^{CLIP} = E[min(\rho_t(\theta)\hat{A}_t^{old},
        clip(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t^{old}) \tag{55}

With the new PPO-clip loss, we can now more practically re-use a batch of data.
The pseudocode is shown in Algorithm 6.  A few things to notice.  First, we can
gather data and pre-compute a bunch of values to reuse later during the
"rollout" where we use the same batch of data multiple times.  Next,
the first PPO-clip update in the inner loop is identical to not using PPO
because :math:`\pi_{new} = \pi_{old}` so :math:`\rho_t=1`.  It's the subsequent
updates that could lead to large gradient updates and that we want to clip.
Last, we can combine PPO-clip with any of the previous methods we talked about.
The pseudocode combines it with A2C, GAE, and entropy regularization (a typical
combination).  For the most part, PPO-clip is orthogonal to the other methods.
In the end, the final algorithm isn't too complicated but that's only after going
through a bunch of theory to get to such a simple computation.

**Algorithm 6: PPO-Clip with A2C/GAE**

.. code-block:: python

    for iteration in range(max_iterations):
        # Collect experience from parallel environments
        batches = parallel_collect_steps(π_θ, n_envs, n_steps)
        samples = [[] for _ in batches]
    
        # Compute GAE and value targets before updating either network
        parallel for i, batch in enumerate(batches):
            gae = 0
    
            for (s_t, a_t, r_t, s_next, terminated, t) in reversed(batch):
                V_old = V_φ(s_t)
                V_next = 0 if terminated else V_φ(s_next)
                δ = r_t + γ * V_next - V_old
                gae = δ + γ * λ * (0 if terminated else gae)
    
                log_p_old = log π_θ(a_t | s_t)
                V_target = V_old + gae
                samples[i].append((s_t, a_t, t, log_p_old, gae, V_target))
    
        # Freeze rollout data for all optimization epochs
        data = detach(concatenate(samples))
    
        for epoch in range(n_epochs):
            for minibatch in shuffle_and_split(data, minibatch_size):
                dθ = 0
                dφ = 0
    
                for (s_t, a_t, t, log_p_old, A_t, V_target) in minibatch:
                    # Clipped surrogate objective
                    log_p = log π_θ(a_t | s_t)
                    ρ = exp(log_p - log_p_old)
                    ρ_clip = clip(ρ, 1 - ε, 1 + ε)
                    L_clip = min(ρ * A_t, ρ_clip * A_t)
    
                    # Entropy-regularized actor gradient
                    H = entropy(π_θ, s_t)
                    dθ += γ**t * grad_θ(L_clip + β_H * H)
    
                    # Critic gradient using the current value estimate
                    dφ += (V_target - V_φ(s_t)) * grad_φ(V_φ(s_t))
    
                # Update both networks after each minibatch
                θ = θ + α * dθ / len(minibatch)
                φ = φ + β * dφ / len(minibatch)

Two more points that I'll mention about practically implementing PPO-clip.
Recall that our original aim with clipping was to ensure that :math:`\pi_{new}`
didn't stray too far from :math:`\pi_{old}` as we re-used data.  The clipping
help of course, but doesn't guarantee anything.  In Algorithm 6, we do a fixed
number of epochs on each batch of data.  It's possible the clipped steps lead
us to far.  We can do better by having an early stopping condition.

The **KL-divergence based early stopping criteria** monitors the average KL 
divergence between the original policy :math:`\pi_{old}` and the new one
:math:`\pi_{new}`:

.. math::

    D_{KL}(\theta_old, \theta) &= E[D_{KL}(\pi_{old}(\cdot|s_t), \pi_{new}(\cdot|s_t))] \\
        &= E[\sum_a \pi_{old}(a_t|s_t) \log\frac{\pi_{old}(a_t|s_t)}{\pi_{new}(a_t|s_t)}] && \text{Def'n of KL Divergence} \\
        &= E[E_{a\sim \pi_{old}}[\log\frac{\pi_{old}(a_t|s_t)}{\pi_{new}(a_t|s_t)}]] \\
        &\approx E[\log\frac{\pi_{old}(a_t|s_t)}{\pi_{new}(a_t|s_t)}] && \text{Monte Carlo estimator} \\
        &= E[-\log\rho_t(\theta_{new})] \\
        \tag{56}

This is relatively easy to implement since we have :math:`\rho_t` already computed.
Typical threshold values might be around :math:`0.01` [OpenAI]_.

The other implementation trick is **advantage normalization** which standardizes
to have zero mean and unit variance across a batch or minibatch of data:

.. math::

    \tilde{A}_t = \frac{\hat{A}_t - \mu_{\hat{A}}}{\sigma_{\hat{A}} + \epsilon} \tag{57}

where :math:`\epsilon` is a small number to avoid blowups as usual.  This
should only be done for the actor gradient.  The value gradient remains
unchanged.

Plugging this change into our batch gradient:

.. math::

   \hat{g}_\theta = \frac{1}{\sigma_{B}+\epsilon} \sum_{t=1}^T (\hat{A}_t - \mu_B)\nabla_\theta \log\pi_\theta(a_t|s_t) \tag{58}

We can see that this looks like adding an additional baseline :math:`\mu_B`
and the :math:`\frac{1}{\sigma_{B}+\epsilon}` term can be thought of as a
dynamic adjustment to the learning rate.  This can help stabilize gradients
and make the training less sensitive to reward magnitudes.  This is particularly
important in RL because the distribution of the training data can change on every
outer loop. This may lead to large fluctuations in the magnitude of advantage
estimates, and thus policy gradients, potentially destabilizing training.


Experiments
===========

With the help of my AI agents, I was able to implement a couple of classic
problems in reinforcement learning below: CartPole and Lunar Lander.
Each has an interactive HTML page (embedded below).  The first tab
shows the learning curve of the algorithms that were run, and the second
shows a couple of examples of the actual run with selectors for where in the
training it happens.  I've added some commentary to each below.

CartPole: learning curves and episode playback
----------------------------------------------

.. raw:: html

    <iframe src="/files/rl-math/cartpole.html"
            title="CartPole learning curves and episode playback"
            width="100%" height="550" loading="lazy"
            style="border:0;max-width:100%;"></iframe>

`Open the CartPole figure separately </files/rl-math/cartpole.html>`__.

Looking at the learning curves, we can see many of the policy gradient methods
are able to max out the score (500) by keeping the pole up the whole time.
The REINFORCE methods weren't able to do so well likely because there is too
much noise, while all the others eventually were able to reach the max score.

If you click on the "Show seed SD" to show the runs across seeds, you'll see
that PPO-clip has one of the lowest per-seed standard deviation as it ramps up.
You'll also notice the curve looks smoother than the others.  This is as
expected and practically one of the reasons why it's so popular compared to the
other non-clipped methods.  The PPO-clip in this problem used KL early stopping
but not advantage normalization.

Lunar Lander: learning curves and episode playback
--------------------------------------------------

.. raw:: html

    <iframe src="/files/rl-math/lunar.html"
            title="Lunar Lander learning curves and episode playback"
            width="100%" height="550" loading="lazy"
            style="border:0;max-width:100%;"></iframe>

`Open the Lunar Lander figure separately </files/rl-math/lunar.html>`__.

We can see that Lunar Lander is a harder problem compared to CartPole.
REINFORCE basically was not able to learn how to properly land.  We see
PPO-clip really shining here being able to both learn faster and reach a 
bigger score.  If you look at the "Episdoe time" tab to see simulations, 
you'll also notice a much bigger qualitative difference too.  

The PPO-clip implementation had both the KL early stopping and advantage
normalization.  Some other tuning (that my agent suggested) was also needed
that included:

* **Longer planning horizons**: Raising :math:`\gamma` from :math:`0.99` to
  `0.999` for all methods, and GAE/PPO :math:`\lambda` from :math:`0.95` to :math:`0.99`.
* **A revised PPO setup**: Increased rollout length from **128 to 1,024 steps
  per environment** across 16 environments, shrank minibatches from **256 to
  64**, and changed the actor learning rate from a constant **0.001** to
  **0.0003 decaying linearly to zero**. We also added an entropy bonus with
  coefficient **0.01**.
* **Smaller REINFORCE batches.** We went from **16 to 4 complete episodes** per
  update batch so the Monte Carlo baseline method could update sooner.

As mentioned, RL problems can be finicky and so even for this relatively easy
problem, it still requires a decent amount of tuning.


Appendix A: Policy Gradient Theorem - Replacing :math:`R(\tau)` with :math:`G_t`
================================================================================

From Equation 8, we have:

.. math::

   R(\tau) &= \sum_{t=0}^{T-1} \gamma^t r_{t} \\
   &= \sum_{k<t} \gamma^t r_{k} + \sum_{k\geq t} \gamma^k r_{k} \\
   &= \sum_{k<t} \gamma^t r_{k} + \gamma^t G_t \\
   \tag{A.1}

The extra :math:`\gamma^t` factor is needed because our definition of :math:`G_t`
starts discounting from time :math:`t`, not from :math:`t=0`.
From here, the expectation leading up to the Policy Gradient Theorem becomes:

.. math::

   E[R(\tau)\nabla \log \pi_\theta (a_t|s_t)] &=
   E[\big(\sum_{k<t} \gamma^t r_{k} \big)\nabla \log \pi_\theta (a_t|s_t)] +
   E[\gamma^t G_t \nabla \log \pi_\theta (a_t|s_t)] \\
   \tag{A.2}

The second term is our desired result so we just need to show that
the first term is zero. For a given :math:`t`, let's define the trajectory that
came before it as :math:`H_t=(s_0,a_0,r_0, \ldots, s_t)`.  Then, we'll
apply the law of iterated expectation to get our results:

.. math::

   E[\big(\sum_{k<t} \gamma^t r_{k} \big)\nabla \log \pi_\theta (a_t|s_t)]
   &= E\Big[E[\big(\sum_{k<t} \gamma^t r_{k} \big)\nabla \log \pi_\theta (a_t|s_t)|H]\Big] \\
   &= E\Big[\big(\sum_{k<t} \gamma^t r_{k} \big)E[\nabla \log \pi_\theta (a_t|s_t)|H]\Big] && \text{past rewards fixed at time }t \\
   &= E\Big[\big(\sum_{k<t} \gamma^t r_{k} \big)\big(\sum_a  \pi_\theta(a|s_t)\nabla \log \pi_\theta (a|s_t)\big)\Big] && \text{conditioned on H, so sum depends only on  }a \\
   &= E\Big[\big(\sum_{k<t} \gamma^t r_{k} \big)\big(\sum_a  \nabla \pi_\theta (a|s_t)\big)\Big] && \text{log derivative trick} \\
   &= E\Big[\big(\sum_{k<t} \gamma^t r_{k} \big)\big(\nabla \sum_a \pi_\theta (a|s_t)\big)\Big] \\
   &= E\Big[\big(\sum_{k<t} \gamma^t r_{k} \big)\big(\nabla 1 \big)\Big] && \pi_\theta \text{ is a probability distribution over }a \\
   &= E\Big[\big(\sum_{k<t} \gamma^t r_{k} \big)\big(0 \big)\Big] \\
   &= 0 \\
   \tag{A.3}

Plugging Equation A.3 back into Equation A.2 gets us to the expression as required.

.. math::

   E[R(\tau)\nabla \log \pi_\theta (a_t|s_t)] &=
   E[\big(\sum_{k<t} \gamma^t r_{k} \big)\nabla \log \pi_\theta (a_t|s_t)] +
   E[\gamma^t G_t \nabla \log \pi_\theta (a_t|s_t)] \\
   E[R(\tau)\nabla \log \pi_\theta (a_t|s_t)] &= E[\gamma^t G_t \nabla \log \pi_\theta (a_t|s_t)] && \text{Eq. A.3} \\
   \tag{A.4}

References
==========

.. [Lambert] Nathan Lambert, "`Reinforcement Learning from Human Feedback <https://rlhfbook.com/course>`__", 2026.

.. [Schulman] Schulman, J., Moritz, P., Levine, S., Jordan, M., and Abbeel, P.. “High-Dimensional Continuous Control Using Generalized Advantage Estimation.” arXiv preprint `arXiv:1506.02438 <https://arxiv.org/abs/1506.02438>`__, 2015.

.. [Sutton] Sutton, R. S., and Barto, A. G. (2018). Reinforcement Learning: An Introduction, 2nd ed.

.. [OpenAI] Josh Achiam, `Spinning Up in Deep RL <https://spinningup.openai.com/en/latest/spinningup/rl_intro.html>`__, OpenAI, 2018.


Notes
=====

.. [#] I've also been debating the value of writing these posts given that everything here can be easily reproduced by an LLM (which in fact I had used to learn more about this subject).  But I ended deciding to write it for a couple of reasons: (1) It's helpful for me to digest what I've learned and take time to try to explain it again a la the `Feynman technique <https://en.wikipedia.org/wiki/Learning_by_teaching>`__, (2) I think it's still pedagogically useful to curate core ideas for posterity.  Besides, who else will feed the LLMs with raw unfiltered human text?  We can't the LLMs be trained on "junk data" from Twitter (aka X) and Reddit users.
.. [#] I know, I know, action :math:`A_t` and advantage :math:`A^\pi` both use the same letter but that's the convention, and usually it's easy to understand the difference from context.
.. [#] Much of this section was derived from Nathan Lambert's RL lecture from his RLHF course [Lambert]_.  After watching his lecture, it inspired me to dig deeper into the math to understand it all in detail.  As I usually do, I expanded on it a bit to present it in a way that answers questions that I had along the way.
