.. title: A Primer on Policy Gradients
.. slug: rl-math
.. date: 2026-10-22 15:30:46 UTC-04:00
.. tags: rl, reinforcement learning, policy gradients, math, mathjax
.. category:
.. link:
.. description:
.. type: text

It's been a long time coming, but I finally got around to really internalizing
a lot of the ideas from reinforcement learning.  In my experience, RL comes up a
lot less often in real world problem compared to supervised learning so I really
never spent a lot of time digging into it simply because I didn't need to.
In cases where it might have fit, usually a simpler solution like a `contextual
bandits <https://en.wikipedia.org/wiki/Multi-armed_bandit#Contextual_bandit>`__
or some more hacky supervised learning method was good enough.  But now
that RL is used heavily in LLM post-training I thought I should have a deeper
(read mathematical) understanding of it.

In the spirit of trying to keeping things shorter [#]_, this post is going to be a
concise primer on a few big ideas in reinforcement learning.  It uses a useful
frame that I got while watching Nathan Lambert's RLHF course [Lambert]_ and,
as usual, builds up the math for some of the key concepts to gain a deeper intuition.
For me at least, I dislike it when you are just presented with disparate
equations without understanding how you got to them.  Many ML explanations
either skip over the derivation, which builds intuition, or go way overboard
explaining the minutiae.  I'm hoping this post will strike a good balance to
give you a clear framework to understand some of the big concepts in RL
concisely with the usual caveat that this isn't my area of expertise and it
won't be exhaustive.


.. TEASER_END
.. section-numbering::
.. raw:: html

    <div class="card card-body bg-light">
    <h1>Table of Contents</h1>

.. contents::
    :depth: 2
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

Equation 1 is often impossible to compute exactly because :math:`f_P(\cdot)` usually does not
have a closed form.  In most cases, the only thing we do have are
samples from our data distribution :math:`P`.  With these samples, we can
approximate the expectation assuming IID samples :math:`x_i` from :math:`P`
using `Monte Carlo estimation <https://en.wikipedia.org/wiki/Monte_Carlo_method>`__
as such:

.. math::

    E_{x\sim X}[\Psi(x)] &= \int f_P(x)\Psi(x) dx \\
                      &\approx \frac{1}{N}\sum_{i=1}^N \Psi(x_i) \\
                      \\ \tag{2}

Notice that if we have *any* integral of this form, we can do the same
Monte Carlo approximation.  This shows up in
`importance sampling <https://en.wikipedia.org/wiki/Importance_sampling>`__
where instead of sampling from :math:`x\sim P`, we sample from a different
distribution (with the same support) :math:`x\sim Q` usually because it'll
either reduce variance or when sampling from :math:`P` is difficult (but where
we still have the functional form of the PDF :math:`f_P(x)`).

Of course, you can't just sample from :math:`Y` and do nothing else, you need
an weighting factor :math:`w(x)=\frac{f_P(x)}{f_Q(x)}` too.  Putting that
together with Equation 2, we get:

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
typically get in ML :math:`\log \mathcal{L(\theta;x)} = \log p({\bf x | \theta})`, a
function of our model parameters :math:`\bf \theta` (recall :math:`\bf x` are our
training data thus constant).  We like to work in log-space because it converts
multiplications into additions, making the computation much simpler.

In neural networks and other areas, we often take the gradient of the
log-likelihood, also known as the
`score function <https://en.wikipedia.org/wiki/Informant_(statistics)>`__ :math:`s(\theta;x)`,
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
the reward is the score in the game with the goal to maximize it.

As usual, we'll formalize this concept with a **Markov Decision Process (MDP)**
as a 5-tuple :math:`\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)`, where:

* :math:`\mathcal{S}` is a finite set of states.
* :math:`\mathcal{A}` is a finite set of actions.
* :math:`\mathcal{P}` is the state transition probability function: :math:`\mathcal{P}(s' \mid s, a) = P(S_{t+1} = s' \mid S_t = s, A_t = a)`
* :math:`\mathcal{R}` is the reward function: :math:`\mathcal{R}(s, a) = E[R_{t+1} \mid S_t = s, A_t = a]`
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
on your input player actions).

Next, it's a **Decision Process** because the RL **agent** is concerned with not just
traversing probabilistically through states (Markov chain) but also taking
successive actions :math:`\mathcal{A}` in those states to achieve goal (reward
:math:`\mathcal{R}`).  It takes these actions in the context of an
**environment** defined by the state transitions and rewards.
The **discount factor** :math:`\gamma` defines how much we value rewards we collect
later vs. now.  In our game example, the reward represents the goal of the player,
which is to maximize the "score", and the environment is simply the actual game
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

   * * Reinforcement Learning
     * Game Analogy
   * * **Agent**
     * The player controlled by the AI.
   * * **Environment**
     * The game itself, including its rules, physics, enemies, and scoring system.
   * * **State** (:math:`s \in \mathcal{S}`)
     * The current game situation, such as the player's position, health, inventory, and nearby enemies.
   * * **Action** (:math:`a \in \mathcal{A}`)
     * A move available to the player, such as moving left, jumping, shooting, or using an item.
   * * | **State-transition function**
       | ( :math:`\mathcal{P}(s' \mid s,a)`)
     * The rules governing how the game changes after the player takes an action. The result may be deterministic or involve randomness.
   * * **Reward function** (:math:`\mathcal{R}(s,a)`)
     * The points or other feedback received after an action, such as earning points for defeating an enemy or losing points for taking damage.
   * * **Discount factor** (:math:`\gamma`)
     * How much the player values points earned later compared with points earned immediately.


Policies, Trajectories and Returns
----------------------------------

Now with the formal definition of an MDP out of the way, let's look
at how we actually create an RL agent.  The big idea is that all the
agent does is iteratively *select the next action* :math:`a_t` at time :math:`t`.
As it selects the next action, the environment (a blackbox) updates the state
:math:`s_{t+1}` we observe and tells us our reward :math:`r_t` for taking the
action at that state (:math:`s_t, a_t`).
Thus, an RL agent is just something that is able to to pick the next action
given the current state.

This is usually implemented as a mapping from state to a probability
distribution over actions called a **policy**:

.. math::

    \pi(a|s) = P(A_t=a | S_t=s) \tag{5}

This is typically implemented as a neural network :math:`\pi_{\theta}` parameterized
by :math:`\theta` (you'll also see :math:`\pi^*`, where :math:`*` denotes the
theoretical optimal policy i.e., perfect decisions).  So our agent is basically
just a neural network that outputs probabilities on what action to take next.

To train the policy, we'll need data.  Data is usually collected in
**episodes**, which are runs in the environment from a clear beginning to end
point (terminal state or success/failure).  The recorded data path of an
episode comes in the form of a **trajectory** (or **trace**) :math:`\tau` where
you have observed an agent (not necessarily your agent) operating in the
environment.

Formally,
that shows up as a vector:

.. math::

   \tau = (S_0, A_0, R_0, S_1, A_1, R_1, \dots S_T) \tag{6}

This can be thought of as a "recording" of the session explored by the agent.
In the case that the traces are collected beforehand for training (via another
agent, an older version of our agent, by a human, or randomly etc.), it's usually known as
**offline** training.  Otherwise if the agent is actively learning while
interacting with the environment it's called **online** training.

Finally, the expected **return** or cumulative discounted reward from time
:math:`t` in state :math:`s` to the end of the trajectory is given by:

.. math::

   G_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k+1} \tag{7}

The return :math:`G_t` at time :math:`t` basically adds up all the
rewards from now into the future discounted by appropriately by powers of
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

   p_\theta(\tau) = P(s_0)\Pi_{t=0}^{T-1} \pi_\theta(a_t | s_t) P(s_{t+1}|s_t,a_t) \tag{9}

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

During training, we'll need an estimate of the return from current and next
states to be able to robustly generate a stable learning signal efficiently.
Notice that the value function is with respect to a policy since changing the
policy will change the future return.  Similarly, we rarely have the exact
value function for a policy, so similarly, we often will learn the value
function parameterized by :math:`\phi` and denote it as :math:`V_\phi(s)`.

Next, we have the **Q-function** or action-value function is similar to the
value function except it estimates the return in state :math:`s` from taking
action :math:`a` given by:

.. math::

   Q^\pi(s,a) &= E_\pi [ G_t | S_t = s, A_t = a ]  \\
              &= E_\pi[r_t + \gamma V^\pi(s') | S_t = s, A_t = a] \\
   \tag{12}

where :math:`s'` is the next state resulting from taking action :math:`a` in
state :math:`s`.  The Q function can be written in terms of the value function
since its return is just the current action/state's return plus the future
returns from the next state.  We need the expectation because the environment
can be stochastic so we need to average over the future potential
rewards/trajectories.

Similar to the value function, the Q-function can also be learned and used to
help understand how a policy is doing, although it's less commonly used than
the value function.  More often the Q-function is used directly to
derive a policy since if you have a good estimate of the q-function, you can
just take the most profitable action at any given state.

Moving on, MDPs have `optimal substructure
<https://en.wikipedia.org/wiki/Optimal_substructure>`__ because of its Markov
property, which means that you can construct an optimal solution to a bigger
problem given optimal solutions to its subproblems.  All dynamic programming
problems have optimal substructure.  This means for our sequential decision
making RL problem, we can use **Bellman's equation**, shown here for the
optimal (:math:`*`) and policy (:math:`\pi`) versions of the Q-function:

.. math::

   Q^*(s, a) &= E[r_t + \gamma \max_{a'} Q^*(s', a') | S_t = s, A_t = a ]
   \\
   Q^\pi(s, a) &= E_\pi[r_t + \gamma \max_{a'} Q^\pi(s', a') | S_t=s, A_t=a]
   \tag{13}

Similar to dynamic programming, we can iteratively apply the Bellman equations
to get convergence.  The optimal version guarantees convergence to optimality,
but the policy version has a weaker guarantee to converge to the true value of
the policy.  We'll use these to derive an update rule for our learning
algorithms later.

Lastly, we have the **advantage function** :math:`A^\pi` [#]_, which defines how much
better a specific action is over the average in a current state.  Using the
above equations we can write it out and expand for given policy :math:`\pi`:

.. math::

   A^\pi(s,a) &= Q^\pi(s, a) - V^\pi(s) \\
    &= E_\pi[r_t + \gamma V^\pi(s') | S_t = s, A_t = a] - V^\pi(s) && \text{Equation 12} \\
   \tag{14}

We'll use the second version along with a separate value function network in
later sections to help make a lower variance estimator compared to Equation 10.


Policy Gradients
================

Policy gradients [#]_ are a type of reinforcement learning that directly aim to
learn a policy :math:`\pi_\theta(a|s)`, usually a neural network parameterized
by :math:`\theta`.  Its input is the observed current state of the environment
:math:`s` and its output is a probability distribution over possible actions
:math:`a`.  This forms the agent which sequentially makes decisions to maximize
rewards in a given environment.

As with most neural network based approaches, we update :math:`\pi_\theta`
with a scaled version of its gradient (hence the name policy gradients) based
on a loss derived from total expected return of our policy in Equation 10.
The general form of the update is:

.. math::

    \Delta \theta \propto \Psi_t \nabla_\theta \log \pi_\theta(a_t|s_t) \tag{15}

where :math:`\Psi_t` relates to how good :math:`a_t` was as an action
(implicitly being related to the return).  It's non-obvious why Equation 15 is
our update so we'll spend time deriving it in the first sub-section.  The rest
of the subsections will focus on the :math:`\Psi` and other "tricks" to make
Equation 15 more viable as a policy gradient.

The Policy Gradient Theorem
---------------------------

The first step in deriving our policy gradient theorem is to define our loss function.
We start at our total expected return in Equation 10  as our loss function:

.. math::

   J(\theta) = E_{\tau \sim p_\theta}[R(\tau)] = \int R(\tau) p_\theta(\tau) d\tau \tag{16}

Now taking the gradient:

.. math::

   \nabla_\theta J(\theta) &= \nabla_\theta \int R(\tau) p_\theta(\tau) d\tau  \\
   &= \int R(\tau) \nabla_\theta p_\theta(\tau) d\tau  \\
   \tag{17}

At this stage, we can't derive a Monte Carlo estimator like in Equation 2 because
:math:`\nabla_\theta p_\theta(\tau)` is not a probability distribution after we apply the
gradient operation.  But we can apply our log derivative trick from Equation 4 to get:

.. math::

   \nabla_\theta J(\theta) &= \int R(\tau) \nabla_\theta p_\theta(\tau) d\tau   \\
   &=  \int R(\tau) p_\theta (\tau) \nabla_\theta \log p_\theta(\tau) d\tau && \text{Equation 4}   \\
   \tag{18}

And that gives us a Monte Carlo estimator that we can use just like in Equation 2!
However, notice that our gradient update in Equation 15 uses actions :math:`a` and states :math:`s`,
not full trajectories :math:`\tau`.  To solve that, we'll need to use Equation 9 which writes
the probability of the full trajectory in terms of the state-action transitions.  Starting
from the gradient of the log policy probability from Equation 18:

.. math::

   \nabla_\theta \log p_\theta(\tau)
   &= \nabla_\theta \log \big[ P(s_0)\Pi_{t=0}^{T-1} \pi_\theta(a_t | s_t) P(s_{t+1}|s_t,a_t) \big] && \text{Equation 9} \\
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
trajectory return :math:`R(\tau)` with only the future rewards we can affect :math:`G_t`.
The proof of this is a bit detailed, so I put it in Appendix A if you're interested.

By replacing :math:`R(\tau)` with :math:`\gamma^t G_t` (in expectation) with
the :math:`\gamma` to ensure discounting is correct, we can now derive the
*rewards to go* variant of the Policy Gradient Theorem, starting from Equation 18:

.. math::

   \nabla_\theta J(\theta) &= \int R(\tau) p_\theta (\tau) \nabla_\theta \log p_\theta(\tau) d\tau  \\
   &= \int R(\tau) p_\theta (\tau) \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t | s_t) d\tau && \text{Equation 19}\\
   &= \int p_\theta (\tau) \sum_{t=0}^{T-1} R(\tau) \nabla_\theta \log \pi_\theta(a_t | s_t) d\tau \\
   &= E_{\tau \sim p_\theta}[\sum_{t=0}^{T-1} R(\tau) \nabla_\theta \log \pi_\theta(a_t | s_t)] \\
   &= \sum_{t=0}^{T-1} E_{\tau \sim p_\theta}[R(\tau) \nabla_\theta \log \pi_\theta(a_t | s_t)] \\
   &= \sum_{t=0}^{T-1} E_{\tau \sim p_\theta}[\gamma^t G_t \nabla_\theta \log \pi_\theta(a_t | s_t)] && \text{replace }R(\tau)\text{ with } \gamma^t G_t \text{ in expectation}\\
   &= \sum_{t=0}^{T-1} E\big[E[\gamma^t G_t \nabla_\theta \log \pi_\theta(a_t | s_t) \big| a_t, s_t]\big] && \text{law of iterated expecetations} \\
   &= \sum_{t=0}^{T-1} E\big[E[\gamma^t G_t | a_t, s_t] \nabla_\theta \log \pi_\theta(a_t | s_t) \big] && \nabla_\theta \log \pi_\theta(a_t | s_t) \text{ fixed given } a_t, s_t \\
   &= \sum_{t=0}^{t-1} \gamma^t E\big[ Q_t^{\pi_\theta}(s_t,a_t) \nabla_\theta \log \pi_\theta(a_t | s_t) \big] && \text{Equation 12} \\
   &= E_{s \sim \rho_\gamma^{\pi_\theta}, a \sim \pi_\theta(\cdot \mid s)}
        [Q^{\pi_\theta}(s,a) \nabla_\theta \log \pi_\theta(a \mid s)] && \text{where }\rho_\gamma^\pi(s) = \sum_{t=0}^{T-1} \gamma^t p_\pi(s_t = s)
   \tag{20}

The final line is the usual statement of the Policy Gradient Theorem.
Using a more compact notation for the expectation, we can use this to derive a
Monte Carlo Estimator where each data point is a sample from a state-action
pair :math:`(a_t, s_t)`:

.. math::

   \nabla_\theta J(\theta) &= E_{\pi_\theta} [Q^{\pi_\theta}(s,a) \nabla_\theta \log \pi_\theta(a \mid s)] \\
   &\approx \frac{1}{N} \sum_{i=1}^N G_t \nabla_\theta \log \pi_\theta(a_t | s_t) \\
   \tag{21}


Policy Gradient Estimators and Credit Assignment
------------------------------------------------

As we saw in Equation 21, the policy gradient estimator ends up having two
parts: a credit assignment (:math:`G_t`), and the gradient of the policy in
log space.  The credit assignment tells us "how good was this action?"
(e.g.  very positive to very negative), and the gradient tells us which
parameters we need to update and in what proportions.  We'll generalize the
credit assignment and call it :math:`\Psi_t` and show how each one can be
related to the original Policy Gradient Algorithm:

.. math::

    \Psi_t \nabla_\theta \log \pi_\theta(a_t|s_t) \tag{22}

Table 2 shows some of the general forms of :math:`\Psi_t` and how they affect
bias and variance.  In the next subsections, we'll go through a few popular
classes of policy gradient algorithms to discuss differences in the credit
assignment as well as mention other differences in the algorithm.  All of
them can trace their roots back to the Policy Gradient Theorem.

.. list-table:: **Table 2: Common Policy Gradient Learning Signals and Their Bias--Variance Trade-offs**
   :header-rows: 1
   :widths: 30 40 15 15
   :class: rl-table

   * - :math:`\Psi_t`
     - Description
     - Variance
     - Bias

   * - :math:`R(\tau) = \sum_{t=0}^{T} r_t`
     - Total trajectory reward (REINFORCE)
     - Highest
     - None

   * - :math:`G_t = \sum_{t'=t}^{T} r_{t'}`
     - Future return from :math:`t` (REINFORCE with reward to go)
     - High
     - None

   * - :math:`G_t - b(s_t)`
     - Baselined return (REINFORCE with baseline)
     - Lower
     - None

   * - :math:`r_t + \gamma V(s_{t+1}) - V(s_t)`
     - Temporal-Differencing residual
     - Low
     - Some

   * - :math:`Q^\pi(s_t, a_t)`
     - State-action value function
     - Medium
     - Depends

   * - :math:`A^\pi(s_t, a_t) = Q^\pi(s_t, a_t) - V^\pi(s_t)`
     - Advantage function
     - Low, with a good :math:`V`
     - None




REINFORCE: Monte Carlo Policy Gradients
---------------------------------------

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

An important note is that Algorithm 1 collects collects trajectories over the
current policy :math:`\pi_\theta`.  The outer loop is basically run some
episodes, compute gradients, and update the model.  It relies on having full
episodes from the model you are training.  Specifically, you need the full
episode in order to compute :math:`G_t` or :math:`R(\tau)`, and the math
assumes these are sampled from the same policy :math:`\pi_\theta`.  These are
things that we can change in later algorithms.


REINFORCE with a Baseline
~~~~~~~~~~~~~~~~~~~~~~~~~

Another variation on REINFORCE is using a baseline that is a function of the
current state.  Using :math:`\Psi_t = G_t - b(s_t)` our gradient update
:math:`\hat{g_\theta}` becomes:

.. math::
    \hat{g_\theta} = \big(G_t - b(s_t)\big) \nabla_\theta\log \pi_\theta (a_t|s_t) \tag{23}

The intuition here is that the expectation of the gradient will stay the same
but the variance will be smaller because of the baseline subtraction.  For
example, if on one sample episode we had a rewards to go of :math:`101` with baseline
:math:`100`, and another sample episode of rewards to go of :math:`-99` with baseline
:math:`-100`, we would get the results shown in Table 3.

.. list-table:: **Table 3: Example of Baseline's Effect on Variance**
   :header-rows: 1
   :widths: 20 25 25 25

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
but the variance has been dramatically reduced.  Any one sample could have a
much bigger gradient but on average it's the same with (hopefully) a small variance.

That last part is important: it's not guaranteed that the baseline will reduce
variance -- it's quite possible that it will increase it if it's not good.  A
common choice for the baseline is an estimate of the value function
:math:`b(s_t) = V\phi(s_t)` that is learned with parameters :math:`\phi`.  This
is basically the "average forward reward in :math:`s_t`", which intuitively
seems like a reasonable baseline, and it is in many situations.

Although sometimes we do add correction factors that empirically work,
adding a baseline has a theoretical basis.  With some of the intuition under
our belt, let's first show the expected gradient is the same with or without baseline,
and then show the value function is usually a good choice for :math:`b(s_t)`
but not necessarily minimal.

First, let's take the expectation of our baseline gradient expression from Equation 23:

.. math::

    E[\hat{g_\theta}] &= E[\big(G_t - b(s_t)\big) \nabla_\theta\log \pi_\theta (a_t|s_t)] \\
                &= E[G_t \nabla_\theta \log \pi_\theta (a_t|s_t)] - E[b(s_t) \nabla_\theta\log \pi_\theta (a_t|s_t)] \\
                &= E[\hat{g}] - E[b(s_t) \nabla_\theta\log \pi_\theta (a_t|s_t)] \\ \tag{24}

The first term is exactly our sans-gradient rewards to go gradient, so it suffices to show that
the second term is 0.  Starting from there:

.. math::

    E[b(s_t) \nabla_\theta\log \pi_\theta (a_t|s_t)] &= \sum_{a_t \sim \pi_\theta} b(s_t) \pi_\theta(a_t|s_t) \nabla_\theta\log \pi_\theta (a_t|s_t) \\
    &= b(s_t) \sum_{a_t \sim \pi_\theta} \pi_\theta(a_t|s_t) \nabla_\theta\log \pi_\theta (a_t|s_t) \\
    &= b(s_t) \sum_{a_t \sim \pi_\theta} \nabla_\theta \pi_\theta(a_t|s_t) && \text{log derivative trick} \\
    &= b(s_t) \nabla_\theta \sum_{a_t \sim \pi_\theta} \pi_\theta(a_t|s_t) \\
    &= b(s_t) \nabla_\theta 1 && \pi_\theta \text{ is a probability distribution}\\
    &= b(s_t) \cdot 0 \\
    &= 0 \\
    \tag{25}

Crucially, :math:`b(s_t)` must only depend on the current state :math:`s_t`,
not on the current action :math:`a_t` as shown in Equation 25.

Next, let's show how the variance of the gradient changes with the baseline.
Starting with the variance:

.. math::

    Var(\hat{g_\theta}) &= E[\lVert \hat{g_\theta} \rVert^2] - \lVert E[\hat{g_\theta}]] \rVert^2 \\
                  &= E[\lVert \hat{g_\theta} \rVert^2] - \lVert E[\hat{g}]] \rVert^2 &&& Eq. 25 \text{ result}\\
        \tag{26}

We can see that only the first term changes with the baseline following from our first result
that the expectation of the gradients are the same.  Let's now solve for the optimal baseline
starting from the expression we want to minimize:

.. math::

   b^* &= \operatorname*{arg\,min}_{b} Var(\hat{g_\theta}) \\
   &= \operatorname*{arg\,min}_{b} E[\lVert \hat{g_\theta} \rVert^2] \\
   &= \operatorname*{arg\,min}_{b} E[\big(G_t - b(s_t)\big)^2 \lVert \nabla_\theta\log \pi_\theta (a_t|s_t) \rVert^2] \\
   &= \operatorname*{arg\,min}_{b} E[\big(G_t - b\big)^2 \lVert z \rVert^2 \Big| s_t] &&& \text{relabel and condition on } s_t \text{ for convenience} \\
   \tag{27}

Now let's take the derivative from Equation 27 with respect to :math:`b` and set it to :math:`0`,
dropping the :math:`|s_t` for clarity:

.. math::

    \frac{\partial}{\partial b  } E[\big(G_t - b\big)^2 \lVert z \rVert^2] &= 0 \\
    -2E[\big(G_t - b\big) \lVert z \rVert^2]] &= 0 \\
    E[G_t \lVert z \rVert^2] - b(s_t)E[\lVert z \rVert^2] &= 0 &&& b(s_t) \text{ independent of future actions}\\
    b(s_t)&= \frac{E[G_t \lVert z \rVert^2]]}{E[\lVert z \rVert^2] } \\
    b(s_t)&= \frac{E[G_t]E[\lVert z \rVert^2] + Cov(G_t, z)}{E[\lVert z \rVert^2] } &&& \text{covariance identity}\\
    b(s_t)&= V(s_t) + \frac{Cov(G_t, z)}{E[\lVert z \rVert^2] } &&& \text{Eq. 11}\\
    \tag{28}

From Equation 28, we can see that the if the covariance between the future returns and the squared
score-gradient magnitude (:math:`\lVert \nabla_\theta\log \pi_\theta (a_t|s_t) \rVert^2`) is low
the value function is a close to optimal as we intuitively described above.

One technical point to note is that the argument depends on :math:`b(s_t)` be
independent of the current actions :math:`a_t` -- this also means statistically
they need to be independent.  You can violate this situation if both the
gradient update :math:`\hat{g_\theta}` and :math:`V(s_t)` are trained from the exact
same episode data.  This will make :math:`\hat{g_\theta}` and :math:`V(s_t)`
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

Something that we didn't explicitly mention is that :math:`G_t - V_\phi(s_t)`
is the error ("actual observed reward" - estimated reward).  Thus, if we use
a scaled MSE loss function :math:`L(\phi)=\frac{1}{2}(G_t - V_\phi(s_t))^2`,
we get back exactly the error expression for the gradient update:

.. math::

    \hat{g_\phi} = G_t - b(s_t) \tag{29}

Another way to think about this quantity is as the advantage :math:`A` how much
better is the current choice action/state in this sample (:math:`G_t`) vs.
average for this state (:math:`V_\phi(s_t)`).  The advantage is used in both
gradient updates for Algorithm 2.  This will come up again in the next section.

Actor-Critic
------------

One of the main drawbacks of REINFORCE is that you to wait until the end of an
episode in order to update the model.  If your environment takes a long time to
simulate such as a physical system or even one that doesn't have specific
ending (e.g., long horizon repeated interactions with a customer), REINFORCE is
not ideal.  Additionally, REINFORCE (even with baselines) still has one source
of variance can further be reduced as we shall see.

Actor-critic reinforcement learning techniques are a broad family of algorithms
that have two components: the policy function (**"actor"**), and value function
(**"critic"**) that helps evaluate the policy.  The keen observer will notice
that REINFORCE with value baselines fit this definition.  While this is true,
actor-critic techniques are generally expected to also allow incremental
updates that do not need a fully episode to be complete.  This last bit is
enabled by Temporal-Differencing (TD) Learning and some extensions of it,
which we'll be covering in this section.


From REINFORCE to Temporal-Differencing Learning
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let's start by looking at REINFORCE with a value baseline from Equation 23.
We'll relabel :math:`G_t - V_\phi(s_t)` as :math:`\hat{A_t^{MC}}` to represent
the Monte Carlo (fancy word for estimated from samples) estimate of the advantage:

.. math::
    \hat{g_\phi} &= \big(G_t - V_\phi(s_t)\big) \nabla_\theta\log \pi_\theta (a_t|s_t) \\
              &= \hat{A}_t^{MC} \nabla_\theta\log \pi_\theta (a_t|s_t) \\
    \tag{30}

The first thing to notice is the fact that we use :math:`G_t` means that we
need to wait until an entire episode finishes so that we can compute all the
discounted rewards.  The other thing to notice is that the rewards
:math:`r_{\tau>t}` for a *single* sample episode can be noisy.  The actions
that the *current* sample episode took could be way off from optimal (maybe
because it's early in training) and thus produce a noisy gradient.

These two limitations lead us to think about replacing those noisy future
return with an estimate it instead.  Luckily, we have a function that does that
already, our value function :math:`V_\phi(s_{t+1})`.  This follows directly
from our definition of advantage in Equation 14 leading us to the one-step
**temporal-differencing** (TD) :math:`\hat{A}_t^{TD}` advantage update:

.. math::

   A(s_t,a_t) &= Q(s_t, a_t) - V_\phi(s_t) && \text{approx. by } G_t - V_\phi(s_t) \\
                  &= E_\pi[r_t + \gamma V_\phi(s_{t+1}) | s_t,a_t] - V_\phi(s) \tag{31}\\
   \hat{A}_t^{TD}   &= r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s) \tag{32}

Thus, we can just directly plug it into our credit assignment framework
:math:`\Psi_t = \hat{A}_t^{TD}` and have our gradient update be:

.. math::

    \hat{g_\phi} = \hat{A}_t^{TD} \nabla_\theta\log \pi_\theta (a_t|s_t) \tag{33}

Notice a few key things about update.



**Algorithm 3: Actor-Critic with One-Step Temporal Differencing**

.. code-block:: python


   for(max_iterations):
    # Collect n_steps, continuing unfinished episodes
    batch = collect_steps(π_θ, n_steps)

    dθ = 0
    dφ = 0

    for (s_t, a_t, r_t, s_next, terminated, t) in batch:
        V_next = 0 if terminated else V_φ(s_next)   
        δ = r_t + γ * V_next - V_φ(s_t)   # Advantage estimator

        dθ += γ^t * δ * grad_θ(log π_θ(a_t | s_t))
        dφ += δ * grad_φ(V_φ(s_t))

    θ = θ + α * dθ / len(batch)
    φ = φ + β * dφ / len(batch)



Proximal Policy Optimization
----------------------------

Generalized Advantage Estimation
--------------------------------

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
