.. title: A Primer on Policy Gradients
.. slug: rl-math
.. date: 2026-12-20 20:49:46 UTC-04:00
.. tags: rl, reinforcement learning, policy gradients, REINFORCE, actor-critic, TD Learning, GAE, PPO, math, mathjax
.. category:
.. link:
.. description:
.. type: text

It's been a long time coming, but I finally got around to going deeper on
reinforcement learning.  In my experience, RL comes up a lot less often in
real-world problems (that I've worked on) compared to other areas in ML, so I really
never spent a lot of time digging into it simply because I didn't need to.  In
cases where it might have fit, usually a simpler solution like a `contextual
bandit <https://en.wikipedia.org/wiki/Multi-armed_bandit#Contextual_bandit>`__
or some more hacky supervised learning method was good enough.  But now
that RL is used heavily in LLM post-training and related areas, I thought I
should have a deeper (read mathematical) understanding of it.

In the spirit of trying to keep things shorter [#]_ (which I've failed at
in this post), it's going to be a concise primer on just the policy gradients
branch of reinforcement learning.  I got inspired to dig deeper after watching
Nathan Lambert's RLHF course [Lambert]_.  As usual, I dug into the math to gain
a deeper intuition and ran some `toy experiments <Experiments_>`__ to demonstrate some of the
algorithms.  I'm hoping this post will strike a good balance of intuition and
rigour for some of the big concepts in RL, which have not been obvious to me
until recently.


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

.. _importance-sampling:

Expectations, Monte Carlo Estimation, and Importance Sampling
-------------------------------------------------------------

We often want to find the expected value :math:`E_{x\sim P}[\Psi(x)]` of a function
:math:`\Psi(x)` with respect to a distribution :math:`P`:

.. math::
    :name: eq-1

    E_{x\sim P}[\Psi(x)] = \int f_P(x)\Psi(x) dx \tag{1}

where :math:`f_P(\cdot)` is the probability density function of :math:`P`
(similarly we can use a sum and probability mass function instead when
:math:`P` is discrete).

`Equation 1 <eq-1_>`__ is often impossible to compute exactly because either
:math:`f_P(\cdot)` or its integral does not have a closed form.  In most cases,
all we have are samples from our data distribution :math:`P`.
With these samples, we can approximate the expectation assuming 
`IID <https://en.wikipedia.org/wiki/Independent_and_identically_distributed_random_variables>`__ 
samples :math:`x_i` from :math:`P` using 
`Monte Carlo estimation <https://en.wikipedia.org/wiki/Monte_Carlo_method>`__
like so:

.. math::
    :name: eq-2

    E_{x\sim P}[\Psi(x)] = \int f_P(x)\Psi(x) dx \approx \frac{1}{N}\sum_{i=1}^N \Psi(x_i) \tag{2}

Notice that if we have *any* integral of this form, we can do the same
`Monte Carlo approximation <eq-2_>`__.

This idea shows up in
`importance sampling <https://en.wikipedia.org/wiki/Importance_sampling>`__
where instead of drawing :math:`x\sim P`, we sample from a different
distribution :math:`Q`.  We just need :math:`f_Q(x)>0` wherever
:math:`f_P(x)>0`.  Usually we do this either to reduce variance or because
sampling from :math:`P` is difficult (but we still have the functional form
of the PDF :math:`f_P(x)`).  Of course, you can't just sample from :math:`Q`
and do nothing else.  You need a weighting factor
:math:`w(x)=\frac{f_P(x)}{f_Q(x)}` too.  Putting that together with
`Equation 2 <eq-2_>`__, this time with IID samples :math:`x_i\sim Q`, we get:

.. math::
    :name: eq-3

    E_{x\sim P}[\Psi(x)] &= \int f_P(x) \Psi(x) dx \\
                      &= \int f_P(x) \frac{f_Q(x)}{f_Q(x)} \Psi(x)  dx \\
                      &= \int f_Q(x) [\frac{f_P(x)}{f_Q(x)} \Psi(x) ] dx \\
                      &= E_{x\sim Q}[\frac{f_P(x)}{f_Q(x)} \Psi(x) ] \\
                      &= E_{x\sim Q}[ w(x) \Psi(x)] \\
                      &\approx \frac{1}{N}\sum_{i=1}^N w(x_i) \Psi(x_i) \\
                      \tag{3}

If we pick :math:`Q` poorly, we can actually *increase* the variance.

This `importance sampling equation <eq-3_>`__ will come in handy `later <cpi_>`__ when we want to use data that
wasn't generated directly by the current model being trained.

Log Derivative Trick
--------------------

The `log derivative trick <https://math.stackexchange.com/questions/2554749/whats-the-trick-in-log-derivative-trick>`__
is a common identity that is used in ML to rewrite our loss function to make
our computation simpler.  First take the log-likelihood function that we
typically see in ML :math:`\log \mathcal{L(\theta;x)} = \log p({\bf x | \theta})`,
which is a function of our model parameters :math:`\bf \theta` (recall that :math:`\bf x` denotes our
training data and is thus constant).  We like to work in log-space because it converts
multiplications into additions, making the computation much simpler.

In neural networks and other areas, we often take the gradient of the
log-likelihood, also known as the
`score function <https://en.wikipedia.org/wiki/Informant_(statistics)>`__ :math:`s(\theta;x)= \nabla \log p({\bf x | \theta})`,
although that name isn't used in ML contexts too often.  We can derive the
trick straight from the definition of the score:

.. math::
   :name: eq-4

   \nabla \log p({\bf x | \theta}) &= \frac{\nabla p({\bf x | \theta})}{p({\bf x | \theta})} && \text{chain rule}\\
   \nabla p({\bf x | \theta}) &= p({\bf x | \theta}) \nabla \log p({\bf x | \theta}) \\
   \tag{4}

Notice the RHS of the `second line <eq-4_>`__ now has the raw pdf/pmf
:math:`p(\cdot)` multiplied by the *gradient* of the log-likelihood.  Why
bother?  Well, once we have the :math:`p(\cdot)` back, we can rewrite the
integral as an expectation and use our good old `Monte Carlo estimator <eq-2_>`__.
This will make a bit more sense when we use it `later <eq-18_>`__.

Reinforcement Learning Basics
=============================

.. _mdp:

Reinforcement Learning and Markov Decision Processes
----------------------------------------------------

`Reinforcement learning (RL) <https://en.wikipedia.org/wiki/Reinforcement_learning>`__
is a branch of machine learning whose goal is to learn an intelligent agent
(not to be confused with an `LLM-based AI agent <https://en.wikipedia.org/wiki/AI_agent>`__)
that can take actions in a dynamic environment in order to maximize a reward
signal.  The prototypical example of an (RL) agent is a game-playing AI that
selects the next action (e.g. left, right, shoot, etc.) in a computer game where
the reward is the score in the game and the goal is to maximize the score.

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
for an example of Markov chains.  In our game example, this defines the game
state and how it evolves (potentially non-deterministically) over time (based
on the input player actions).

Next, it's a **Decision Process** because the RL **agent** is concerned with not just
traversing probabilistically through states (Markov chain) but also taking
successive actions :math:`\mathcal{A}` in those states to achieve a goal (reward
:math:`\mathcal{R}`).  It takes these actions in the context of an
**environment** defined by the state transitions and rewards.
The **discount factor** :math:`\gamma` defines how much we value rewards we collect
later vs. now.  In our game example, the reward represents the goal of the player,
which is to maximize the "score", and the environment is simply the game engine
and how it responds to your actions.

The `following table <table-1_>`__ summarizes this game analogy more concisely.  We'll get more
into the mathematical details in the `next subsection <policies_>`__.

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
   :name: table-1
   :widths: 35 65
   :header-rows: 1
   :class: rl-table table-bordered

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


.. _policies:

Policies, Trajectories and Returns
----------------------------------

Now with the `formal definition of an MDP <mdp_>`__ out of the way, let's look
at how we actually create an RL agent.  The big idea is that all the
agent does is iteratively *select the next action* :math:`a_t` at time :math:`t`.
As it selects the next action, the environment (a black box) updates the state
:math:`s_t \rightarrow s_{t+1}` we observe and tells us our reward :math:`r_t` for taking the
action at that state (:math:`s_t, a_t`).
Thus, an RL agent is just something that is able to pick the next action
given the current state.

This can be implemented as a mapping from state to a probability
distribution over actions called a **policy**:

.. math::
    :name: eq-5

    \pi(a|s) = P(A_t=a | S_t=s) \tag{5}

This `policy <eq-5_>`__ is typically implemented as a neural network
:math:`\pi_{\theta}` parameterized by :math:`\theta` (you'll also see :math:`\pi^*`, where :math:`*` denotes the
theoretically optimal policy, i.e., perfect decisions).  So in this view, our
agent is basically just a neural network that outputs probabilities on what
action to take next. (Note: There are also other indirect ways to define a
policy without having it generated directly by neural network outputs
that we won't cover here.)

To train the policy, we'll need data.  Data is usually collected in
**episodes**, which are runs in the environment from a clear beginning to an end
point (terminal state of success/failure).  The recorded data path of an
episode comes in the form of a **trajectory** (or **trace**) :math:`\tau` where
you have observed an agent (not necessarily your agent) operating in the
environment.

Let's say we take :math:`T` actions.  After the last one, :math:`a_{T-1}`, we
get :math:`r_{T-1}` and end up in :math:`s_T`.  Formally, that shows up
as a vector:

.. math::
   :name: eq-6

   \tau = (S_0, A_0, R_0, S_1, A_1, R_1, \dots, S_T) \tag{6}

This `trajectory <eq-6_>`__ can be thought of as a "recording" of the session explored by the agent.
To keep the notation simple, I'll assume that once the current state, action
and next state are known, the rewards are deterministic, but this doesn't really
affect all that much else.

In the case that the traces are collected (via another
agent, an older version of our agent, by a human, or randomly, etc.) and used to train
an agent *after*, it's usually known as **offline** reinforcement learning.
Otherwise, if the agent is actively learning while interacting with the
environment, it's called **online** reinforcement learning.  Similarly, **on-policy**
refers to the agent learning from data generated from its own policy, whereas
**off-policy** is where the agent can learn from data generated by a different
policy.

Finally, the expected **return** or cumulative discounted reward from time
:math:`t` in state :math:`s` to the end of the trajectory is given by:

.. math::
   :name: eq-7

   G_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k} \tag{7}

The return :math:`G_t` at time :math:`t` basically adds up all the
rewards from now into the future, discounted by appropriate powers of
:math:`\gamma`.
When talking about the return for a full trajectory :math:`\tau`, we often use
this notation:

.. math::
   :name: eq-8

   R(\tau) = G_0 = \sum_{t=0}^{T-1} \gamma^t r_{t} \tag{8}

Similarly, for a policy :math:`\pi_\theta` sometimes we want to analyze the
probability of seeing an entire trajectory :math:`\tau`.  Since we have a
memoryless Markov process, we can nicely factor our joint trajectory distribution
like so:

.. math::
   :name: eq-9

   p_\theta(\tau) = P(s_0)\prod_{t=0}^{T-1} \pi_\theta(a_t | s_t) P(s_{t+1}|s_t,a_t) \tag{9}

where :math:`P(s_{t+1}|s_t,a_t)` is the probability of our environment moving
from :math:`s_t` to :math:`s_{t+1}` given action :math:`a_t`.  Notice the environmental
factors (:math:`P`) do not depend on :math:`\theta` so when we take the gradient, these will
drop out as we will see `later <eq-19_>`__.

Using `Equations 8 <eq-8_>`__ and `9 <eq-9_>`__, our ultimate goal is to maximize the total expected
return of our policy:

.. math::
   :name: eq-10

   E_{\tau \sim p_\theta}[R(\tau)] = \int R(\tau) p_\theta(\tau) d\tau \tag{10}

We'll see that we rarely use `Equation 10 <eq-10_>`__ to learn our policy because its Monte
Carlo gradient estimator's variance is too high to use directly.


.. _value-functions:

V, Q, Bellman, and Advantage Equations
--------------------------------------

We'll also need to define a few more quantities that will be useful in our
practical implementations of RL.  First up is the **value function** that
estimates the expected future return from time :math:`t`:

.. math::
   :name: eq-11

   V^\pi(s) = E_\pi [ G_t | S_t = s ] \tag{11}

We'll use the `value function <eq-11_>`__ to compare the reward from a given action versus
the "average action" taken, which will help us reduce the variance of our gradient updates.
Notice that the value function is with respect to a policy :math:`\pi` since
changing the policy will change the future returns.  Similarly, we rarely have
the exact value function for a policy, so we often learn the value function
parameterized by :math:`\phi` and denote it as :math:`V_\phi(s)`.

Next, we have the **Q-function** or action-value function, which is similar to the
value function in that it estimates the future return by specifically taking
action :math:`a` in state :math:`s`.  It's given by:

.. math::
   :name: eq-12

   Q^\pi(s,a) &= E_\pi [ G_t | S_t = s, A_t = a ]  \\
              &= E_\pi[r_t + \gamma V^\pi(s') | S_t = s, A_t = a] \\
   \tag{12}

where :math:`s'` is the next state resulting from taking action :math:`a` in
state :math:`s`.  The `Q-function <eq-12_>`__ can be written in terms of the `value function <eq-11_>`__
since its return is just the current action/state's return plus the future
returns from the next state.  We need the expectation in both cases because the
environment and returns can be stochastic so we need to average over the future
potential rewards/trajectories.  Similar to the value function, the Q-function
can also be learned and used to help understand how a policy is doing.  In some
algorithms, the Q-function is used directly to derive a policy since if you
have a good estimate of the Q-function, you can just take the most profitable
action at any given state.

Moving on, MDPs have the `optimal substructure
<https://en.wikipedia.org/wiki/Optimal_substructure>`__ property because of their Markov
property, which means that you can construct an optimal solution to a bigger
problem given optimal solutions to its subproblems.  All dynamic programming
problems have optimal substructure.  This means for our sequential
decision-making RL problem, we can use **Bellman's equation** shown here for the
optimal (:math:`*`) and policy (:math:`\pi`) versions of the Q-function:

.. math::
   :name: eq-13

   Q^*(s, a) &= E[r_t + \gamma \max_{a'} Q^*(s', a') | S_t = s, A_t = a ]
   \\
   Q^\pi(s, a) &= E_\pi[r_t + \gamma \sum_{a'} \pi(a'|s') Q^\pi(s', a') | S_t=s, A_t=a]
   \tag{13}

The difference is what we do once we get to :math:`s'`.  For the optimal
Q-function we pick the best action.  If we're evaluating our policy, we
have to average over what it'll actually do next.

For a finite MDP with bounded rewards and :math:`\gamma < 1`, we can
iteratively apply the `Bellman equations <eq-13_>`__ to get convergence to
:math:`Q^*` and :math:`Q^\pi`, respectively under some mild theoretical
assumptions.  

Lastly, we have the **advantage function** :math:`A^\pi` [#]_, which defines how much
better a specific action is over the average in the current state.  Using
`Equations 11 <eq-11_>`__ and `12 <eq-12_>`__, we can write it out and expand for a given policy :math:`\pi`:

.. math::
   :name: eq-14

   A^\pi(s,a) &= Q^\pi(s, a) - V^\pi(s) \\
    &= E_\pi[r_t + \gamma V^\pi(s') | S_t = s, A_t = a] - V^\pi(s) && \href{#eq-12}{\text{Q-function}} \\
   \tag{14}

We'll use a variation of the `second version <eq-14_>`__ in `later sections
<one-step-td_>`__ to help make a lower-variance estimator compared to a
gradient estimator derived from `Equation 10 <eq-10_>`__.

Policy Gradients
================

Policy gradients [#]_ are a type of reinforcement learning that aim to directly
learn a policy :math:`\pi_\theta(a|s)`, usually a neural network parameterized
by :math:`\theta`.  Its input is the observed current state of the environment
:math:`s` and its output is a probability distribution over possible actions
:math:`a`.  This forms the agent which sequentially makes decisions to maximize
rewards in a given environment.  

We're going to start with `Equation 10 <eq-10_>`__, repeated here for convenience:

.. math::

    E_{\tau \sim p_\theta}[R(\tau)] = \int R(\tau) p_\theta(\tau) d\tau

Estimating this quantity is actually pretty easy.  Simulate a (very large)
number of episodes and average over them.  The part that is not easy is taking
the gradient so that we can update our policy.

Ideally, we'd like to work with individual state transitions so we can
figure out how much credit to give each action.  Fortunately, the
`Policy Gradient Theorem <pg-theorem_>`__ [SuttonPG]_ gives us the theoretical
foundation for it, and with some additions (in `later sections <credit-assignment_>`__)
we can create a much more streamlined algorithm.  This will transform
`Equation 10 <eq-10_>`__ into a simplified gradient update we can apply as:

.. math::
    :name: eq-15

    \Delta \theta \propto \Psi_t \nabla_\theta \log \pi_\theta(a_t|s_t) \tag{15}

where :math:`\nabla_\theta \log \pi_\theta(a_t|s_t)` is the score for the action we took, and
:math:`\Psi_t` can be thought of as a `"credit assignment" <credit-assignment_>`__ to scale it.  We can see
how this works in `later subsections <surrogate_>`__.  We'll begin with deriving the
`Policy Gradient Theorem <pg-theorem_>`__ and then move on to some discussion and other ways to
understand the update.

.. _pg-theorem:

The Policy Gradient Theorem
---------------------------

The first step in deriving the policy gradient theorem is to define our
objective function.  We want to maximize the total expected return from
`Equation 10 <eq-10_>`__.

.. math::
   :name: eq-16

   J(\theta) := E_{\tau \sim p_\theta}[R(\tau)] = \int R(\tau) p_\theta(\tau) d\tau \tag{16}

Now taking the gradient:

.. math::
   :name: eq-17

   \nabla_\theta J(\theta) &= \nabla_\theta \int R(\tau) p_\theta(\tau) d\tau  \\
   &= \int R(\tau) \nabla_\theta p_\theta(\tau) d\tau  \\
   \tag{17}

From `Equation 17 <eq-17_>`__, we can't derive a Monte Carlo estimator like in `Equation 2 <eq-2_>`__ because
:math:`\nabla_\theta p_\theta(\tau)` is not a probability distribution after we apply the
gradient operator.  But we can apply our `log derivative trick <Log Derivative Trick_>`__ from `Equation 4 <eq-4_>`__ to get:

.. math::
   :name: eq-18

   \nabla_\theta J(\theta) &= \int R(\tau) \nabla_\theta p_\theta(\tau) d\tau   \\
   &=  \int R(\tau) p_\theta (\tau) \nabla_\theta \log p_\theta(\tau) d\tau && \href{#eq-4}{\text{Log derivative trick}}   \\
   \tag{18}

This `transformation <eq-18_>`__ brings back a :math:`p_\theta(\cdot)` factor, which allows
us to define a Monte Carlo estimator just like in `Equation 2 <eq-2_>`__, which gets us one
step closer!
However, notice that `Equation 18 <eq-18_>`__ is still in terms of the full trajectory :math:`\tau`.
To get down to individual actions, we'll need to use
`Equation 9 <eq-9_>`__, which writes the probability of the full trajectory in terms of the
state-action transitions.  Starting from the gradient of the log trajectory
probability from `Equation 18 <eq-18_>`__:

.. math::
   :name: eq-19

   \nabla_\theta \log p_\theta(\tau)
   &= \nabla_\theta \log \big[ P(s_0)\prod_{t=0}^{T-1} \pi_\theta(a_t | s_t) P(s_{t+1}|s_t,a_t) \big] && \href{#eq-9}{\text{Trajectory probability}} \\
   &= \nabla_\theta \Big( \log P(s_0) + \sum_{t=0}^{T-1} \big[\log \pi_\theta(a_t | s_t) + \log P(s_{t+1}|s_t,a_t)\big] \Big) \\
   &= \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t | s_t) && \text{only }\pi_\theta \text{ is a function of } \theta \\
   \tag{19}

This shows how we got to the gradient of the log policy from `Equation 15
<eq-15_>`__.  We still have to work out how much credit to give each action though.

Now before we get to the `actual estimator <eq-21_>`__, we should notice that the `return <eq-8_>`__
:math:`R(\tau)` depends on the whole trajectory (steps :math:`0,\ldots,T-1`),
but we're going to update our policy on a single state-action pair (or a batch of them) at time :math:`t`.
This means we're rewarding (or penalizing) a particular action for things
that had already occurred in the past at times :math:`<t`.
Since the action at time :math:`t` has no control over previously gained
rewards, its expected contribution to the policy gradient is the same whether
we include those rewards or leave them out.
In other words, we should replace the total trajectory return :math:`R(\tau)` with
only the future rewards we can affect :math:`\gamma^t G_t` (`Eq. 7 <eq-7_>`__).  The
proof of this is a bit detailed, so I put it in `Appendix A <appendix-a_>`__ if
you're interested.

So far we've assumed a finite trajectory stopping at :math:`T`.  For deriving
the Policy Gradient Theorem, it's a bit cleaner to let the trajectory go on
forever.  We can imagine a simple modification to the environment such that
we just stay in the terminal state forever with zero additional reward.
We'll also assume bounded rewards, a stationary policy and
environment, and :math:`0 \leq \gamma < 1`.

Let's start with `Equation 18 <eq-18_>`__ for an episode cut off at :math:`T`
steps, with `return <eq-8_>`__ :math:`R_T(\tau)`.  We'll let :math:`T` go to
infinity and call the resulting return :math:`R(\tau)` and its `expectation <eq-16_>`__
:math:`J(\theta)`.  Then we'll drop the past rewards as in `Appendix A <appendix-a_>`__.
We'll also gloss over some technical details here and assume we can interchange
the gradient and limit.

.. math::
   :name: eq-20

   \nabla_\theta J(\theta)
   &= \lim_{T\to\infty} E\Big[R_T(\tau)\nabla_\theta\log p_\theta(\tau)\Big] && \href{#eq-18}{\text{Trajectory gradient}} \\
   &= \lim_{T\to\infty}\sum_{t=0}^{T-1} E[R_T(\tau)\nabla_\theta\log\pi_\theta(a_t|s_t)] && \href{#eq-19}{\text{Trajectory score}} \\
   &= \sum_{t=0}^{\infty} E[R(\tau)\nabla_\theta\log\pi_\theta(a_t|s_t)] \\
   &= \sum_{t=0}^{\infty} E[\gamma^t G_t\nabla_\theta\log\pi_\theta(a_t|s_t)] && \href{#eq-a-4}{\text{Reward to go}} \\
   &= \sum_{t=0}^{\infty} E\big[E[\gamma^t G_t \nabla_\theta \log \pi_\theta(a_t | s_t) \big| a_t, s_t]\big] && \text{law of iterated expectations} \\
   &= \sum_{t=0}^{\infty} E\big[E[\gamma^t G_t | a_t, s_t] \nabla_\theta \log \pi_\theta(a_t | s_t) \big] && \nabla_\theta \log \pi_\theta(a_t | s_t) \text{ fixed given } a_t, s_t \\
   &= \sum_{t=0}^{\infty} \gamma^t E\big[ Q_t^{\pi_\theta}(s_t,a_t) \nabla_\theta \log \pi_\theta(a_t | s_t) \big] && \href{#eq-12}{\text{Q-function}} \\
   &= \sum_{t=0}^{\infty} \gamma^t E\big[ Q^{\pi_\theta}(s_t,a_t) \nabla_\theta \log \pi_\theta(a_t | s_t) \big] && Q_t^{\pi_\theta}(s_t,a_t) = Q^{\pi_\theta}(s_t,a_t) \text{ by stationarity and infinite time horizon} \\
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

The `final line <eq-20_>`__ is the usual statement of the Policy Gradient Theorem.
The derivation introduces a couple of intermediate values for
:math:`\rho_\gamma^\pi` and :math:`d^\pi` which are the **discounted state
visitation frequency** and **normalized discounted state visitation
distribution**, respectively.  We also replaced
:math:`Q_t^{\pi_\theta}(s_t,a_t) = Q^{\pi_\theta}(s_t,a_t)`, which is valid for
a stationary policy with an infinite-horizon MDP.  The former is a
time-dependent Q-function where its value may change depending on how much time
is left, a detail related to the finite vs. infinite time horizon which I won't 
go into detail on.

Having done all that, we actually don't need the full derivation in `Equation 20 <eq-20_>`__
to derive our Monte Carlo estimator.  We can start with this intermediate line
from `Equation 20 <eq-20_>`__:

.. math::
   :name: eq-21

   \nabla_\theta J(\theta) &= \sum_{t=0}^\infty E_{\tau\sim p_\theta} [\gamma^t G_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)] \\
   &=E_{\tau\sim p_\theta} [\sum_{t=0}^\infty \gamma^t G_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)] \\
   &\approx \hat{g}_\theta := \frac{1}{N}\sum_{i=1}^N \sum_{t=0}^{T_i-1} \gamma^t G_t^{(i)} \nabla_\theta \log \pi_\theta(a_t^{(i)} \mid s_t^{(i)}) \\
   \tag{21}

where :math:`\hat{g}_\theta` is our estimate of the policy gradient and
:math:`i` indexes the :math:`N` trajectories in our batch.  Here I'm back
to sampling complete finite episodes, with :math:`T_i` actions in episode :math:`i`.
This is fine since we can still use the assumption that once an episode ends,
all the remaining rewards are zero (hence any gradient updates will be zero as
well).  The inner sum is the contribution from a single trajectory.  The
expression inside it forms the basis of all the policy gradient methods we
present here.

.. _surrogate:

True Objective vs. Surrogate Objective
--------------------------------------

It's very convenient that our true objective in `Eq. 16 <eq-16_>`__ has such a simple
gradient update *per timestep* shown in `Eqs. 15 <eq-15_>`__/`21 <eq-21_>`__, rewritten here:

.. math::
   :name: eq-22

   J(\theta) &= E_{\tau \sim p_\theta}[R(\tau)] = \int R(\tau) p_\theta(\tau) d\tau \\
   \hat{g}_\theta &= \frac{1}{N}\sum_{i=1}^N \sum_{t=0}^{T_i-1} \gamma^t \hat{g}_{\theta,t}^{(i)} \\
   \hat{g}_{\theta,t}^{(i)} &= \Psi_t^{(i)} \nabla_\theta \log \pi_\theta(a_t^{(i)} \mid s_t^{(i)}) \\
   \tag{22}

A few things to call out in this form.  First, in `Eq. 21 <eq-21_>`__ we
defined the trajectory/batch form of the gradient.  We're also defining the
*per timestep* gradient :math:`\hat{g}_{\theta,t}` for a given state/action
(I'll drop the :math:`i` when it's clear from context).  This is the
predominant form we'll be working with throughout the post.  Second, we
conveniently left the :math:`\gamma^t` in the `second line <eq-22_>`__ so
that we don't have to keep carrying it around when we do our analysis of
the per timestep gradient.  Lastly, we use the placeholder :math:`\Psi_t` to
represent the rewards.  We'll look at this in a bit more detail in the `next subsection <credit-assignment_>`__.

Once we have the simple gradient expression in `Equation 22 <eq-22_>`__, we'll
often want to use a "trick" where we can *imagine* that our loss function is
actually just the anti-derivative of this expression holding :math:`s_t`,
:math:`a_t` and :math:`\Psi_t` fixed.
One small detail.  We're maximizing this expression for the actor, so if
you're using gradient descent, stick a minus sign in front of it.
This is usually known as a **surrogate loss** which can be written as:

.. math::
   :name: eq-23

   \mathcal{L} = E[\Psi_t \log \pi_\theta (a_t|s_t)] && \text{Surrogate loss, assuming } \Psi_t \text{ const.} \\
   \tag{23}

Practically, we only ever work with expressions like the gradient update in
`Equation 22 <eq-22_>`__ so this allows us to modify ("hack"?) the loss more easily.  We'll
use this tactic `later on <Entropy Regularization_>`__ when we modify the gradient without going back to the
`policy gradient theorem <pg-theorem_>`__.  This is also only one type of surrogate loss.  We'll
also see `another variant <cpi_>`__ later on.

.. _credit-assignment:

Policy Gradient Estimators and Credit Assignment
------------------------------------------------

As we saw in `Equation 21 <eq-21_>`__, the policy gradient estimator ends up having two
parts: a credit assignment (:math:`G_t`), and the gradient of the policy in
log space.  Another way to look at this split is that the credit assignment
tells us "how good was this action?" (e.g.  very positive to very negative),
and the gradient tells us which parameters we need to update and in what
proportions.  In later methods, we'll see that the latter shows up in each
method we'll introduce with only changes to the credit assignment.
We'll denote the credit assignment by :math:`\Psi_t` and in later sections
show how it is related to the `original Policy Gradient Theorem <pg-theorem_>`__.  Repeating
the `main equation <eq-22_>`__ here:

.. math::
     :name: eq-24

     \hat{g}_{\theta,t} = \Psi_t \nabla_\theta \log \pi_\theta(a_t|s_t) \tag{24}

`Table 2 <table-2_>`__ shows some of the general forms of :math:`\Psi_t` and how they affect
bias and variance.  Bias refers to whether our estimator in expectation matches
the true gradient :math:`\nabla_\theta J(\theta)`; variance refers to how noisy
the gradient estimator is around its expected value.  In the next sections,
we'll go through a few popular classes of policy gradient algorithms to discuss
differences in the credit assignment as well as mention other differences in
the algorithm.  All of them can trace their roots back to the
`Policy Gradient Theorem <pg-theorem_>`__.

Here's the mapping to sections so you can follow along:

* `The Policy Gradient Theorem`_, `REINFORCE: Monte Carlo Policy Gradients`_: REINFORCE [Williams]_, REINFORCE with reward to go (`rows 1 and 2 <table-2_>`__)
* `REINFORCE with a Baseline`_: REINFORCE with baseline (`row 3 <table-2_>`__)
* `Actor-Critic Temporal-Difference Learning`_: One-step TD advantage estimator (Actor-critic) (`row 4 <table-2_>`__)
* `N-step TD and Generalized Advantage Estimation`_: :math:`n`-step TD advantage estimator, Generalized Advantage Estimation (GAE) [Schulman]_ (`rows 5 and 6 <table-2_>`__)

.. list-table:: **Table 2: Common Policy Gradient Learning Signals and Their Bias-Variance Trade-offs**
   :name: table-2
   :header-rows: 1
   :widths: 5 30 40 15 15
   :class: rl-table table-bordered

   * - 
     - :math:`\Psi_t`
     - Description
     - Variance
     - Bias

   * - 1\.
     - :math:`R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t`
     - `Full return <eq-8_>`__, no extra :math:`\gamma^t` (`REINFORCE <reinforce_>`__)
     - Very high
     - None

   * - 2\.
     - :math:`G_t = \sum_{t'=t}^{T-1} \gamma^{t'-t} r_{t'}`
     - `Future return <eq-7_>`__ from :math:`t` (`REINFORCE with reward to go <reinforce_>`__)
     - High
     - None

   * - 3\.
     - :math:`G_t - b(s_t)`
     - `Baselined return <eq-25_>`__ (`REINFORCE with baseline <baseline_>`__)
     - Lower with a good baseline
     - None

   * - 4\.
     - :math:`r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)`
     - `One-step TD advantage estimator <one-step-td_>`__ (Actor-critic)
     - Typically low
     - Potential

   * - 5\.
     - :math:`\hat{A}_t^{(n)} = \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t)`
     - :math:`n`-`step TD advantage estimator <gae_>`__
     - Tunable with :math:`n`
     - Potential, tunable with :math:`n`

   * - 6\.
     - :math:`\hat{A}_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{T-t-1} (\gamma\lambda)^l \delta_{t+l}^{\hat{V}}`
     - `Generalized Advantage Estimation (GAE) <gae_>`__
     - Tunable with :math:`\lambda`
     - Potential, tunable with :math:`\lambda`


.. _reinforce:

REINFORCE: Monte Carlo Policy Gradients
=======================================

REINFORCE (REward Increment = Non-negative Factor × Offset Reinforcement ×
Characteristic Eligibility) [Sutton]_ is one of the earliest algorithms that is
a direct instantiation of the `Policy Gradient Theorem <pg-theorem_>`__.  It is shown in
Python-flavoured pseudocode listed in `Algorithm 1 <algorithm-1_>`__, which uses the *reward to go*
variation with :math:`\Psi_t = G_t`.  For the `full-return version <eq-8_>`__
(`row 1 of Table 2 <table-2_>`__), we'd compute :math:`R(\tau)` once per
episode and use it for every action in that episode.

.. _algorithm-1:

**Algorithm 1: Basic REINFORCE algorithm with reward to go**

.. code-block:: python

   for(max_iterations):
       episodes = collect_episodes(π_θ)
       dθ = 0
       for episode in episodes:
           G = 0
           for t in T-1 .. 0:
               G = r_t + γ * G
               dθ += γ^t * G * grad(log π_θ(a_t | s_t))

       θ = θ + α * dθ / len(episodes)

Notice that `Algorithm 1 <algorithm-1_>`__ collects trajectories over the
current policy :math:`\pi_\theta`.  The outer loop basically collects
episodes, computes gradients, and updates the model.  It relies on having full
episodes from the model you are training.  Specifically, you need the full
episode in order to compute :math:`G_t` or :math:`R(\tau)`, and the math
assumes these are sampled from the same policy :math:`\pi_\theta`.  These are
things that we can change in `later algorithms <Actor-Critic_>`__.

Since basic REINFORCE is pretty much an instantiation of the
`Policy Gradient Theorem <pg-theorem_>`__, there isn't much more to say about `Algorithm 1 <algorithm-1_>`__.  However, one
important variation is described in the `next section <baseline_>`__ that will also set us
up for more modern methods later in the post.

.. _baseline:

REINFORCE with a Baseline
-------------------------

Another variation on REINFORCE is using a baseline that is *specifically a
function of only the current state*.  Using :math:`\Psi_t = G_t - b(s_t)`, our
`gradient update <eq-24_>`__ :math:`\hat{g}_{\theta,t}` becomes:

.. math::
    :name: eq-25

    \hat{g_{\theta,t}} = \big(G_t - b(s_t)\big) \nabla_\theta\log \pi_\theta (a_t|s_t) \tag{25}

The intuition here is that the expectation of the gradient will stay the same
but the variance will be smaller because of the baseline subtraction.  For
example, if in one sample episode we had a reward to go of :math:`101` with a baseline of
:math:`100`, and in another a reward to go of :math:`-99` with a baseline of
:math:`-100`, we would get the results shown in `Table 3 <table-3_>`__.

.. list-table:: **Table 3: Example of Baseline's Effect on Variance**
   :name: table-3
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
   * - Mean weight
     - +1
     -
     - +1
   * - Variance
     - 10,000
     -
     - 0

In `this example <table-3_>`__, the mean weight is the same with or without the baseline,
but the variance has been dramatically reduced.  Of course, we still have to
multiply each weight by the `gradient of the log policy <eq-24_>`__ to get the actual
gradient update.  We'll work out what happens to its variance `below <eq-28_>`__.

It's not guaranteed that the baseline will reduce variance -- it's quite
possible that it will increase it if it's not good.  A
common choice for the baseline is an estimate of the `value function <eq-11_>`__
:math:`b(s_t) = V_\phi(s_t)` that is a learned model with parameters :math:`\phi`.  This
is basically the "average forward reward in state :math:`s_t`", which intuitively
seems like a reasonable baseline because it strips out the baseline reward in
that state and just keeps the delta.  This usually allows us to get closer to
estimating the true gradient.

Adding a baseline is not just hand-waving though.  It does have a theoretical basis.
We'll first show the expected gradient is `the same with or without a baseline <eq-27_>`__
(i.e., it has no bias), and then show the value function is usually a good
choice for :math:`b(s_t)` but `not necessarily minimal <eq-30_>`__.

First, let's take the expectation of our baseline gradient expression from `Equation 25 <eq-25_>`__:

.. math::
    :name: eq-26

    E_{\tau \sim \pi_\theta}[\hat{g_{\theta,t}}] &= E_{\tau \sim \pi_\theta}[\big(G_t - b(s_t)\big) \nabla_\theta\log \pi_\theta (a_t|s_t)] \\
                &= E_{\tau \sim \pi_\theta}[G_t \nabla_\theta \log \pi_\theta (a_t|s_t)] - E_{s_t,a_t}[b(s_t) \nabla_\theta\log \pi_\theta (a_t|s_t)] \\ \tag{26}

The `first term <eq-26_>`__ is exactly our sans-baseline reward-to-go gradient (which we've
shown in the `Policy Gradient Theorem <pg-theorem_>`__ has no bias), so it suffices to show that
the `second term <eq-26_>`__ is 0.  Note: we switched the expectation from trajectory to
:math:`(s_t,a_t)` in the second term because it only depends on those values,
while the first term depends on future returns :math:`G_t` so it still needs
the trajectory.

Starting from the `second term <eq-26_>`__:

.. math::
    :name: eq-27

    E_{s_t,a_t}[b(s_t) \nabla_\theta\log \pi_\theta (a_t|s_t)] &= E_{s_t}\big[E_{a_t \sim \pi_\theta(s_t)}[b(s_t) \nabla_\theta\log \pi_\theta (a_t|s_t)]\big] \\
    &= E_{s_t}\big[\sum_{a_t} b(s_t) \pi_\theta(a_t|s_t) \nabla_\theta\log \pi_\theta (a_t|s_t)\big] \\
    &= E_{s_t}\big[b(s_t) \sum_{a_t} \pi_\theta(a_t|s_t) \nabla_\theta\log \pi_\theta (a_t|s_t)\big] \\
    &= E_{s_t}\big[b(s_t) \sum_{a_t} \nabla_\theta \pi_\theta(a_t|s_t)\big] && \href{#eq-4}{\text{Log derivative trick}} \\
    &= E_{s_t}\big[b(s_t) \nabla_\theta \sum_{a_t} \pi_\theta(a_t|s_t)\big] \\
    &= E_{s_t}\big[b(s_t) \nabla_\theta 1\big] && \pi_\theta \text{ is a probability distribution}\\
    &= E_{s_t}\big[b(s_t) \cdot 0\big] \\
    &= 0 \\
    \tag{27}

Crucially, :math:`b(s_t)` must only depend on the current state :math:`s_t`,
not on the current action :math:`a_t` as shown in `Equation 27 <eq-27_>`__.  Thus adding
*any* baseline that depends only on the current state does not add any bias
to our estimator.

Next, let's show how the variance of the gradient changes with the baseline.
Since our gradient is a vector, we'll use the sum of the variances of its
components.  Let's label the policy score :math:`z_t :=
\nabla_\theta\log\pi_\theta(a_t|s_t)` to save some typing.  Taking expectations
over trajectories sampled from our policy, we get:

.. math::
    :name: eq-28

    \operatorname{Var}(\hat{g}_{\theta,t})
        &= E[\lVert\hat{g}_{\theta,t}\rVert^2] - \lVert E[\hat{g}_{\theta,t}]\rVert^2 \\
        &= E[\lVert\hat{g}_{\theta,t}\rVert^2] - \lVert E[G_t z_t]\rVert^2
            && \href{#eq-26}{\text{Split the expectation}},\ \href{#eq-27}{\text{baseline term is zero}} \\
        &= E[(G_t-b(s_t))^2\lVert z_t\rVert^2] - \lVert E[G_t z_t]\rVert^2
            && \href{#eq-25}{\text{REINFORCE with a baseline}}
        \tag{28}

Notice that after using `Equations 26 <eq-26_>`__/`27 <eq-27_>`__, the
`second term <eq-28_>`__ doesn't depend on the baseline at all.  So we can drop it
when looking for the optimal baseline [WuBaseline]_.

Now how do we minimize the `first term <eq-28_>`__ over a *function*?  Let's make the
(impractical) assumption that we can pick a different constant :math:`b(s)`
for each state :math:`s`.  Changing the baseline in one state doesn't
affect the contribution from any other state, so we can solve a bunch of
much simpler problems, one for each state we visit:

.. math::
   :name: eq-29

   b^* &= \operatorname*{arg\,min}_{b} E[(G_t-b(S_t))^2\lVert z_t\rVert^2]
       && \href{#eq-28}{\text{Gradient variance}} \\
       &= \operatorname*{arg\,min}_{b} \sum_s P(S_t=s)
           E[(G_t-b(s))^2\lVert z_t\rVert^2\mid S_t=s]
       && \text{condition on the state} \\
   b^*(s) &= \operatorname*{arg\,min}_{c} E[(G_t-c)^2\lVert z_t\rVert^2\mid S_t=s]
       && \text{pick a constant for state }s
   \tag{29}

Now we just have to differentiate the last expectation in
`Equation 29 <eq-29_>`__ with respect to a scalar :math:`c` and set the
result to zero.  Writing :math:`s` for the condition :math:`S_t=s`, we get:

.. math::
    :name: eq-30

    \frac{\partial}{\partial c} E[(G_t-c)^2\lVert z_t\rVert^2\mid s]
        &= -2E[(G_t-c)\lVert z_t\rVert^2\mid s] = 0 \\
    c E[\lVert z_t\rVert^2\mid s] &= E[G_t\lVert z_t\rVert^2\mid s] \\
    b^*(s) &= \frac{E[G_t\lVert z_t\rVert^2\mid s]}{E[\lVert z_t\rVert^2\mid s]} \\
           &= E[G_t\mid s] + \frac{\operatorname{Cov}(G_t,\lVert z_t\rVert^2\mid s)}{E[\lVert z_t\rVert^2\mid s]}
              && \text{covariance identity} \\
           &= V^\pi(s) + \frac{\operatorname{Cov}(G_t,\lVert z_t\rVert^2\mid s)}{E[\lVert z_t\rVert^2\mid s]}
              && \href{#eq-11}{\text{Value function}}
    \tag{30}

So when is the value function a good baseline?  From `Equation 30 <eq-30_>`__,
it's when the covariance between the return and the *squared length* of
the policy score in that state is small relative to the denominator.
In particular, if they're uncorrelated, the value function is optimal.
(If the denominator is zero, the score is zero in that state so any baseline
will do.)

One technical point to note is that this argument depends on using *only*
:math:`b(s_t)` without any sort of dependence on :math:`a_t` -- this also means
that you can't indirectly use it either.  You can violate this situation if both the
gradient update :math:`\hat{g_{\theta,t}}` and :math:`V(s_t)` are trained from the exact
same episode data.  This will indirectly make :math:`\hat{g_{\theta,t}}` update
based on future rewards and the action through :math:`V(s_t)`, which violates our
assumption.  The easy way to solve for this is to update :math:`V(s_t)` at the
*end* of the outer loop so that it is only used for the *next* policy with a
fresh batch of episode data generated from a different policy as we'll see
`below <algorithm-2_>`__.

`Algorithm 2 <algorithm-2_>`__ shows the REINFORCE algorithm with a value baseline.  In this
variant, we fit a separate model for :math:`V_\phi(s)`, parameterized by
:math:`\phi`, and only update it *after* all the gradients have been computed.

.. _algorithm-2:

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
that its prediction residual is simply :math:`G_t - V_\phi(s_t)` ("observed
return - estimated return").  If we use a scaled MSE loss function
:math:`L(\phi)=\frac{1}{2}(G_t - V_\phi(s_t))^2`, the *negative* gradient
gives us the direction we want to move in to reduce the loss:

.. math::
    :name: eq-31

    \hat{g}_{\phi,t} = -\nabla_\phi L(\phi) = (G_t - V_\phi(s_t)) \nabla_\phi V_\phi(s_t) \tag{31}

Another way to think about this prediction residual is as the `Monte Carlo advantage
estimator <eq-32_>`__ :math:`\hat{A}^{MC}`.  How much better or worse was the current
action/state in this sample (:math:`G_t`) vs. the average estimate for this state
(:math:`V_\phi(s_t)`)?  The advantage is used in both gradient updates for
`Algorithm 2 <algorithm-2_>`__.  This will come up again in the `next section <Actor-Critic_>`__.

Actor-Critic
============

One of the main drawbacks of `REINFORCE <reinforce_>`__ is that you have to wait until the end of an
episode in order to update the model.  If your environment takes a long time to
simulate (e.g., a physical system) or doesn't have a specific
ending (e.g., long-horizon repeated interactions with a customer), `REINFORCE <reinforce_>`__ is
not ideal.  Additionally, `REINFORCE <reinforce_>`__ (even with `baselines <baseline_>`__) still has one source of variance that can be reduced further `as we shall see <one-step-td_>`__.

Actor-critic reinforcement learning techniques are a broad family of algorithms
that help address this limitation.  They have two components: the policy
network (**"actor"**) that selects the next action, and the value network
(**"critic"**) that helps evaluate the policy.  The keen observer will notice
that `REINFORCE with a value baseline <baseline_>`__ fits this definition
precisely.  While true, actor-critic techniques are generally expected to also
allow incremental updates that do not require a full episode to be completed.
This last bit is enabled by `Temporal-Difference (TD) <one-step-td_>`__
Learning and some extensions of it, which we'll be covering in this section.

.. _one-step-td:

Actor-Critic Temporal-Difference Learning
-----------------------------------------

Let's start by looking at `REINFORCE with a value baseline <baseline_>`__ from `Equation 25 <eq-25_>`__.
We'll relabel :math:`G_t - V_\phi(s_t)` as :math:`\hat{A_t^{MC}}` to represent
the Monte Carlo (fancy word for estimated from samples) estimate of the advantage:

.. math::
    :name: eq-32

    \hat{g}_{\theta,t}^{MC} &= \big(G_t - V_\phi(s_t)\big) \nabla_\theta\log \pi_\theta (a_t|s_t) \\
                      &= \hat{A}_t^{MC} \nabla_\theta\log \pi_\theta (a_t|s_t) \\
    \tag{32}

The first thing to notice is that using :math:`G_t` means we
need to wait until an entire episode finishes so that we can compute all the
discounted rewards.  The other thing to notice is that the rewards
:math:`r_{t'>t}` for a *single* sample episode can be noisy.  The actions
that our *current* episode takes after :math:`t` could be way off from optimal
(maybe because it's early in training or some random event happens) and thus
produce a noisy reward signal.

These two limitations lead us to replacing the noisy future observed
returns in :math:`G_t` with an average estimate of them instead.  Luckily, we
have a function that does that already: our `value function <eq-11_>`__
:math:`V_\phi(s_{t+1})`!  This follows directly from our definition of
advantage in `Equation 14 <eq-14_>`__ leading us to the one-step **temporal-difference**
(TD) learning :math:`\hat{A}_t^{TD}` advantage estimator:

.. _eq-33:

.. math::
   :name: eq-34

   A^\pi(s_t,a_t) &= Q^\pi(s_t, a_t) - V^\pi(s_t) \\
              &= E_\pi[r_t + \gamma V^\pi(s_{t+1}) | s_t,a_t] - V^\pi(s_t) && \text{By def'n of }\href{#eq-14}{\text{Advantage function}} \\
              &= E_\pi[G_t | s_t,a_t] - V^\pi(s_t) && \text{By def'n of }\href{#eq-12}{\text{Q-function}} \tag{33}\\
   \hat{A}_t^{TD}  &= \hat{G}_t - V_\phi(s_t) \\
                   &= r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t) \tag{34}

This step of replacing future returns :math:`G_t` with an estimate
(i.e., :math:`\hat{G}_t = r_t + \gamma V_\phi(s_{t+1})`)
is called **bootstrapping** (NOT to be confused with
`statistical bootstrapping <https://en.wikipedia.org/wiki/Bootstrapping_(statistics)>`__; totally
different concept).  Also notice that we generally don't have the exact value function :math:`V^\pi`
and instead use a learned approximation :math:`V_\phi`, which we will discuss further `below <eq-37_>`__.
Now with this `new advantage estimator <eq-34_>`__, we can directly plug it into our `credit assignment framework <credit-assignment_>`__
:math:`\Psi_t = \hat{A}_t^{TD}` and have our gradient
update be:

.. math::
    :name: eq-35

    \hat{g}_{\theta,t}^{TD} = \hat{A}_t^{TD} \nabla_\theta\log \pi_\theta (a_t|s_t) \tag{35}

Notice a few key things about `this update <eq-35_>`__.  First, we solved the noisy future return
problem because we no longer rely on a specific observed episode's reward
(:math:`G_t`) to assign credit.  Instead, we use our value function
(:math:`V_\phi(s)`) to estimate the average reward from future states.  This
obviously depends on having a good value function, but generally works well in
this context.  Second, since we got rid of our dependency on observed future
returns, we can incrementally update the model without having to finish an
entire episode.  We can even run things `in parallel <a2c_>`__, which we'll briefly mention later.
Lastly, this is not a big departure from `REINFORCE with baselines <baseline_>`__.  All we're
doing is basically replacing the future returns :math:`G_t` with the current
reward and the value function.  The updates remain essentially the same.

`This update <eq-35_>`__ isn't without trade-offs though.  It usually reduces the
variance, but it *can* introduce some bias.  We know from `Equations 26 <eq-26_>`__/`27 <eq-27_>`__ that using
future returns with a baseline does not introduce any bias to the gradient
update:

.. math::
    :name: eq-36

    E[G_t \nabla_\theta\log \pi_\theta (a_t|s_t)]
    &= E[(G_t - V_\phi(s_t))\nabla_\theta\log \pi_\theta (a_t|s_t)] \\
    &= E[\hat{A}_t^{MC} \nabla_\theta\log \pi_\theta (a_t|s_t)] \\
                            \tag{36}

`REINFORCE <reinforce_>`__ satisfies `the equality <eq-36_>`__ because we're estimating :math:`Q^\pi` with
:math:`G_t`, which results in no bias and similarly with adding the value
baseline (note: this is only true in expectation.  Any individual gradient
update will likely be different).
Now instead of using :math:`G_t`, let's start with our bootstrapping from
`Equation 34 <eq-34_>`__ and analyze how it relates to `Equation 36 <eq-36_>`__:

.. math::
    :name: eq-37

    E[\hat{A}_t^{TD} \nabla_\theta\log \pi_\theta (a_t|s_t)] &= E[\big(r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)\big)\nabla_\theta\log \pi_\theta (a_t|s_t)]  && \href{#eq-34}{\text{One-step TD advantage}} \\
                            &= E[\big(r_t + \gamma V^\pi(s_{t+1}) + \gamma\epsilon(s_{t+1}) - V_\phi(s_t)\big)\nabla_\theta\log \pi_\theta (a_t|s_t)]  && \epsilon(s) := V_\phi(s) - V^\pi(s) \\
                            &= E[\big(r_t + \gamma V^\pi(s_{t+1}) - V_\phi(s_t)\big)\nabla_\theta\log \pi_\theta (a_t|s_t)]  
                               + \gamma E[\epsilon(s_{t+1})\nabla_\theta\log \pi_\theta (a_t|s_t)] \\
                            &= E[\big(Q^\pi(s_t,a_t) - V_\phi(s_t)\big)\nabla_\theta\log \pi_\theta (a_t|s_t)]  
                               + \gamma E[\epsilon(s_{t+1})\nabla_\theta\log \pi_\theta (a_t|s_t)] && \href{#eq-12}{\text{Q-function}}\\
                            &= E[\big(G_t - V_\phi(s_t)\big)\nabla_\theta\log \pi_\theta (a_t|s_t)]  
                               + \gamma E[\epsilon(s_{t+1})\nabla_\theta\log \pi_\theta (a_t|s_t)] && \href{#eq-12}{\text{Q-function}} \\
                            &= E[G_t \nabla_\theta\log \pi_\theta (a_t|s_t)] + \gamma E[\epsilon(s_{t+1})\nabla_\theta\log \pi_\theta (a_t|s_t)] && \href{#eq-36}{\text{Baseline cancellation}}\\
                            \tag{37}

We introduced an error function :math:`\epsilon(s)` to denote how far our
approximation is from the exact value function.  Notice that our baseline can
still use our approximation :math:`V_\phi` since baselines (that are only dependent on the current state)
do not add bias. 
From `Equation 37 <eq-37_>`__, we can see that the bias is
:math:`\gamma E[\epsilon(s_{t+1})\nabla_\theta\log \pi_\theta (a_t|s_t)]`.
In practice, the trade-off of having lower variance per update and being able
to update more frequently more than compensates for this bias.

`Algorithm 3 <algorithm-3_>`__ shows some pseudo-code for actor-critic with `one-step temporal
difference learning <one-step-td_>`__.  We can see that it's very similar to `Algorithm 2
<algorithm-2_>`__ (REINFORCE with a value baseline).  The main difference is
that we're using bootstrapping so we can update more frequently even before an
episode ends.  As a technical note, this is a type of approximation
because we can pick up episodes midway through a trajectory at a certain state,
but that state was generated with the old policy.  This leads to a potential
mismatch compared to replaying the entire episode in REINFORCE.  This is a bit
theoretical since in practice actor-critic policy gradients work a lot better.

.. _algorithm-3:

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


.. _gae:

N-step TD and Generalized Advantage Estimation
----------------------------------------------

In the `previous subsection <one-step-td_>`__, we used *one-step* TD learning in `Equation 34 <eq-34_>`__, which
uses one observed reward from :math:`t` in addition to a discounted value function for
future returns.  In contrast, our Monte Carlo return from `REINFORCE <reinforce_>`__ uses
all the observed future rewards.  We can do something in between using **n-step
temporal-difference** (TD) learning:

.. math::
   :name: eq-38

   \hat{G}^{(1)}_t &= r_t + \gamma V_\phi(s_{t+1}) && \href{#eq-34}{\text{one-step TD}}\\
   \hat{G}^{(2)}_t &= r_t + \gamma r_{t+1} + \gamma^2 V_\phi(s_{t+2}) && \text{two-step TD} \\
   \ldots \\
   \hat{G}^{(n)}_t &= \sum_{k=0}^{n-1}\gamma^k r_{t+k} + \gamma^n V_\phi(s_{t+n}) && \text{n-step TD}\\
   \tag{38}

This naturally leads to an updated advantage estimator

.. math::
   :name: eq-39

   \hat{A}_t^{TD(n)}  &= \hat{G}^{(n)}_t - V_\phi(s_t) \\
                      &= \sum_{k=0}^{n-1}\gamma^k r_{t+k} + \gamma^n V_\phi(s_{t+n}) 
                         - V_\phi(s_t) \\
    \tag{39}

The trade-off is similar to that of `one-step TD learning <one-step-td_>`__.  Instead of just bootstrapping after one step,
we wait for :math:`n` reward observations in a trace, and then compute the
`policy gradient above <eq-35_>`__.  Smaller :math:`n` typically lowers the variance (similar
to `one-step TD learning <one-step-td_>`__) but causes higher bias, while larger :math:`n` has larger
variance but lower bias (similar to `REINFORCE <reinforce_>`__).

One challenge with n-step TD learning is picking an :math:`n`.  We can instead
have a smoother interpolation using **Generalized Advantage Estimation (GAE)** [Schulman]_,
which combines advantage estimates over multiple horizons.  Recall our `one-step
TD advantage estimate <eq-34_>`__ at time :math:`t`, introducing :math:`\delta_t`
(the one-step "advantage error") notation for convenience:

.. math::
   :name: eq-40

   \delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t) \tag{40}

This is an estimate for a single point in time :math:`t`.  We can combine this
type of estimate for multiple horizons for however many observations we have as:

.. math::
   :name: eq-41

   \hat{A}_t^{GAE} = \delta_t + \gamma\lambda\delta_{t+1} + (\gamma\lambda)^2\delta_{t+2} +\ldots \tag{41}

Here we discount each of the `TD error estimates <eq-40_>`__ using :math:`\gamma` as usual, but have
an extra hyperparameter :math:`\lambda` to control interpolation between the
two extremes.  :math:`\lambda=0` is equivalent to `one-step TD learning <one-step-td_>`__ while
:math:`\lambda=1` is equivalent to the full episode return from `REINFORCE <reinforce_>`__.  To
see the latter equivalence, notice that the :math:`V_\phi(s_t)` terms cancel
out.  Similar to `one-step <one-step-td_>`__ and `n-step TD learning <eq-38_>`__, the bias arises from an
estimated :math:`V_\phi(s_{t+n})` in the :math:`\hat{G}_t^{(n)}` term.  With exact
value functions, this would be unbiased.

`GAE <eq-41_>`__ allows a smoother interpolation and a more practical way to leverage TD
learning without having to select a specific :math:`n`.  `Algorithm 4 <algorithm-4_>`__ shows the
pseudo-code for GAE.  A few things to notice:

1. The overall form is similar to the `one-step TD algorithm <algorithm-3_>`__ except we process
   the transitions backwards in time to make things efficient, as in
   `Algorithm 2 <algorithm-2_>`__.
2. Similar to `Algorithm 2 <algorithm-2_>`__, we also take a gradient update for each partial
   time-step in the inner loop: :math:`[1,n], [2,n], \ldots,[n,n]`.  Although
   the updates are correlated, they give new information about each state
   from each new :math:`\nabla \log \pi_\theta (a_t|s_t)`.
3. The `value update <algorithm-4_>`__ is derived in the same way as `Equation 31 <eq-31_>`__, which just
   turns out to be the advantage update :math:`\hat{A}_t^{GAE}` in front
   of the value function gradient.

Other than that, it's a relatively straightforward extension of the previous
algorithms.  In practice, this form is used more often than the previous ones
for the advantages mentioned above.

.. _algorithm-4:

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
based on our observed data.  However, our observed data depends on our current
policy interacting with an environment.  Early on in the training process,
noisy environments or advantage estimates may cause our policy to prematurely
settle on a poor policy.  In these cases, our policy keeps favoring
high-probability actions it knows about and doesn't discover potentially new states
that may lead to a more optimal policy.  To encourage exploration, we can 
add an entropy regularization term.  For a refresher on
entropy, see my previous post on `maximum entropy distributions
<link://slug/maximum-entropy-distributions>`__.

Our policy defines a probability distribution over the action space (in a given
state), so the entropy can be defined as:

.. math::
   :name: eq-42

   H(\pi_\theta(\cdot|s)) = -\sum_{a\in \mathcal{A}} \pi_\theta(a|s)\log \pi_\theta(a|s) \tag{42}

A couple quick facts about entropy in this context.  For a discrete
distribution (like our policy), maximum entropy occurs with a uniform
distribution with value :math:`\log K` for a :math:`K`-choice action space
(plug :math:`\frac{1}{K}` into `Eq. 42 <eq-42_>`__).  Maximizing entropy is
equivalent to minimizing KL divergence from the uniform distribution :math:`U`
(see my previous post for a more detailed treatment of `KL divergence <link://slug/variational-bayes-and-the-mean-field-approximation>`__):

.. math::
   :name: eq-43

   D_{KL}(\pi || U) &= \sum_{a\in \mathcal{A}} \pi \log(\frac{\pi}{U}) \\
                    &= \sum_{a\in \mathcal{A}} \pi \log(\pi) 
                       - \sum_{a\in \mathcal{A}} \pi \log(U) \\
                    &= -H(\pi)
                       - \sum_{a\in \mathcal{A}} \pi \log(\frac{1}{K}) && \text{uniform distribution} \\
                    &= -H(\pi) - \log(\frac{1}{K}) && \pi \text{ is a probability distribution} \\
                    &= \log(K) - H(\pi) \\
                    \tag{43}

Thus, our entropy regularizer is equivalent to biasing our loss towards the
uniform distribution (hence exploring new states).  

So now we can work this regularizer into our policy gradient with our
**surrogate loss** from `Equation 23 <eq-23_>`__.  This is convenient since practically we
only work with expressions in this policy gradient form.  With this surrogate
loss function, we can easily add the entropy regularizer like so:

.. math::
   :name: eq-44

   \mathcal{L}(\theta) &= E[\hat{A}_t \log \pi_\theta (a_t|s_t) + \beta H(\pi_\theta(\cdot|s_t))] \\
   \nabla_\theta\mathcal{L}(\theta) &= E[\hat{A}_t \nabla_\theta\log \pi_\theta (a_t|s_t) + \beta \nabla_\theta H(\pi_\theta(\cdot|s_t))] \\
   \tag{44}

Here :math:`\beta` is a hyperparameter that controls the strength of regularization, and
as `previously discussed <surrogate_>`__ :math:`\hat{A}_t` is treated as a constant.

Next, let's look at the second term in `Equation 44 <eq-44_>`__ and expand the gradient of the entropy regularizer:

.. math::
    :name: eq-45

    \nabla_\theta H(\pi_\theta) &= -\nabla_\theta \sum_{a} \pi_\theta \log\pi_\theta(a) \\
                  &= -\sum_{a} (\nabla_\theta \pi_\theta) (\log\pi_\theta(a) + 1) && \text{product rule}\\
                  &= -\sum_{a} (\nabla_\theta \pi_\theta) \log\pi_\theta(a) -\nabla_\theta \sum_{a} \pi_\theta  \\
                  &= -\sum_{a} (\nabla_\theta \pi_\theta) \log\pi_\theta(a) && \pi_\theta \text{ is a probability dist.} \\
                  &= -\sum_{a}  \log\pi_\theta(a) \nabla_\theta \pi_\theta \\
                  &= -\sum_{a}  \log\pi_\theta(a) \pi_\theta \nabla_\theta \log \pi_\theta && \href{#eq-4}{\text{Log derivative trick}}\\
                  &= -E[\log\pi_\theta(a) \nabla_\theta \log \pi_\theta] \\
    \tag{45}

which has a familiar form that looks like our policy gradient.  Plugging `Equation 45 <eq-45_>`__ into `Equation 44 <eq-44_>`__, we get a simplified expression:

.. math::
   :name: eq-46

   \nabla_\theta \mathcal{L}(\theta) &= E[\hat{A}_t \nabla_\theta\log \pi_\theta (a_t|s_t) + \beta \nabla_\theta H(\pi_\theta(\cdot|s_t))] \\
                           &= E[(\hat{A}_t - \beta\log \pi_\theta(a_t|s_t))\nabla_\theta\log \pi_\theta (a_t|s_t)] \\
   \tag{46}

From this point of view, our `entropy term <eq-46_>`__ regularizes our advantage credit
assignment.  When :math:`\pi_\theta(a|s)` is large, the term is small and
negligible; when :math:`\pi_\theta(a|s)` is small, the term gets bigger and
gives a bonus to the advantage.  Thus we push the policy towards low
probability actions, effectively towards a uniform distribution.

:math:`\beta=0.01` is a common starting point for the entropy hyperparameter
although it very much depends on the problem.  Since it affects the advantage,
you should scale it for the desired effect.


.. _a2c:

A2C (Advantage Actor-Critic)
----------------------------

One final topic on actor-critic is a modification called Advantage Actor Critic
(A2C) [WuA2C]_.  The major change from existing algorithms is that episodes are
collected in parallel.  Many implementations will use `n-step TD learning <eq-38_>`__ or
`GAE <gae_>`__ with `entropy regularization <Entropy Regularization_>`__.

`Algorithm 5 <algorithm-5_>`__ shows pseudo-code for A2C.  It should look familiar except the
data collection and gradient computations are done in parallel.  It also adds
in `entropy regularization <eq-46_>`__.  The main benefit is that you can practically run
multiple independent environments, which can reduce the variance by averaging
out the gradient updates.

The last thing I'll mention is that A2C came after the original algorithm
Asynchronous Advantage Actor Critic (A3C) [Mnih]_.  The main difference is that A3C
used asynchronous gradient updates.  Asynchronous updates generally seem to
be not worth the added complexity because worker threads start to have
inconsistent policies and stale gradients.  It appears A2C has superseded it
for the most part.

.. _algorithm-5:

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


.. _ppo:

Proximal Policy Optimization (PPO)
==================================

The previous sections have mainly focused on the gradient estimator with
changes to the basic `REINFORCE <reinforce_>`__ policy gradient to improve the bias / variance
`trade-off <table-2_>`__.  We also briefly touched upon how
`A2C <a2c_>`__ improves computational efficiency by parallelizing things.  One area that
we have not yet talked about is *sample efficiency*.

You'll notice that in `Algorithms 1 <algorithm-1_>`__ through `5
<algorithm-5_>`__, we basically throw away collected episode data right after
we use it so that it matches the
policy it was generated from.  This is the crux of these on-policy methods
we've been discussing.  However, we can do *a bit* of re-use of the data
without moving to full-blown off-policy methods, allowing us to improve sample efficiency.

This section will discuss a modification to the optimization of policy gradient
algorithms called **Proximal Policy Optimization (PPO)** [PPOPaper]_ that can
improve sample efficiency.  The context is that we are able to gather online
batches from the current policy, but gathering them is relatively expensive (e.g.  robotics,
expensive simulations, LLMs), so we would like to be able to have *some* re-use of
data.  We can use any of the previously presented topics with PPO like
`actor-critic <Actor-Critic_>`__, `GAE <gae_>`__ and `A2C <a2c_>`__, which is a popular combination.

.. _trpo:

.. admonition:: Trust Region Policy Optimization (TRPO) and PPO-Penalty

    PPO has its roots in `Trust Region Policy Optimization (TRPO)
    <https://spinningup.openai.com/en/latest/algorithms/trpo.html>`__ [SchulmanTRPO]_ [OpenAI]_,
    which aimed to constrain how large an update you should make to a policy.
    TRPO was less practical because it relied on solving (or approximating)
    second-order optimization problems.  This led to `PPO-penalty
    <https://spinningup.openai.com/en/latest/algorithms/ppo.html>`__ [OpenAI]_, which built
    upon that by changing the hard constraint into a soft one that could be added
    to the loss function, which could be used directly in gradient-based
    learning algorithms.  There's also a simpler variant called
    `PPO-clip <PPO-Clip_>`__.  My guess is that a big part of why it's
    so popular is that with a bit of tuning it can
    do just as well as TRPO on some problems [Engstrom]_.  And it's a lot
    simpler to implement since we can use good old stochastic gradient descent
    [PPOPaper]_.  Also, the former two methods have a lot of technical details
    that are only loosely connected with `PPO-clip <PPO-Clip_>`__ so we'll
    be omitting them for this treatment.
    
We'll be focusing on the `PPO-clip <PPO-Clip_>`__ variant of PPO because that seems to be the most
popular variant.  The main objective we're trying to achieve is that for each batch
of data we gather, we want to use that batch *multiple times* to update our policy.
On a theoretical level, our policy gradient algorithms only let us update our
policy based on data from the policy that generated the data.  On a practical
level, if we re-use the batch data too much, we potentially could destroy the
performance of our policy by making updates that stray too far from our current
policy, causing the training process to destabilize and potentially collapse.
The idea then is to clip the probability ratio in the objective.  At some
point we stop getting extra credit for pushing a good action's probability up
or a bad one's down.  Let's make this more concrete.

Performance Difference Lemma
----------------------------

First, we'll need to define a *new* `surrogate objective <cpi_>`__ that will help set up
`PPO <ppo_>`__ (as well as `TRPO <trpo_>`__, which we don't cover here).  Since we want to reuse a
batch of data multiple times, we need to look at the difference between our
objective with a new policy :math:`\pi':=\pi_\theta'` (that we're learning) vs.
the old policy :math:`\pi=\pi_{\theta_{old}}` (that we sampled data from).  This
leads us to the **performance difference lemma** [KakadeLangford]_, which is usually stated as:

.. math::
    :name: eq-47

    J(\pi') - J(\pi) =  \frac{1}{1-\gamma}E_{s\sim d^{\pi'}, a\sim \pi'}\big[A^\pi(s,a)\big] \tag{47}
   
It is not at all obvious how this lemma came about.  So let's derive it!
Starting with the `LHS <eq-47_>`__ and our `exact objective <eq-16_>`__:

.. math::
    :name: eq-48

    J(\pi') - J(\pi) = 
        E_{\tau\sim p_{\pi'}}\big[ \sum_{t=0}^\infty \gamma^t r_{t} \big] 
      - E_{\tau\sim p_{\pi}}\big[ \sum_{t=0}^\infty \gamma^t r_{t} \big] \\
        \tag{48}

Here the complication is that we're taking two expectations over different
distributions.  So we'll break it down into smaller pieces.  Let's imagine we
follow the new policy :math:`\pi'` for :math:`t` steps, and then follow the old
policy afterwards, as shown in `Table 4 <table-4_>`__ below.  Let's call the
expected return from the start of the game under this strategy :math:`J_t`.

.. list-table:: **Table 4: Which policy do we follow at each step?**
   :name: table-4
   :header-rows: 1
   :stub-columns: 1
   :widths: 28 20 20 32
   :class: rl-table table-bordered

   * - Expected return
     - Step 0
     - Step 1
     - Step 2 onwards
   * - :math:`J_0`
     - Old
     - Old
     - Old
   * - :math:`J_1`
     - **New**
     - Old
     - Old
   * - :math:`J_2`
     - **New**
     - **New**
     - Old

So what do we gain by following the new policy for *one more step*?
We can write the incremental performance difference as:

.. math::
   :name: eq-49

   J_{t+1} - J_t &= \gamma^t E_{\tau\sim p_{\pi'}}\big[Q^\pi(s_t, a_t) - V^\pi(s_t)\big] \\
    &= \gamma^t E_{\tau\sim p_{\pi'}}\big[A^\pi(s_t, a_t)\big] \\ 
    \tag{49}

where :math:`s_t` and :math:`a_t` are arrived at according to our new policy
:math:`\pi'`.  `Equation 49 <eq-49_>`__ says that the incremental benefit for step
:math:`t` is the expected value of taking the new policy's action (:math:`a_t`)
in state :math:`s_t`, and then following the old policy afterwards
(:math:`Q^\pi(s_t,a_t)`) minus the expected benefit from the current state
(:math:`V^\pi(s_t)`) i.e., the `advantage <eq-14_>`__ of taking action :math:`a_t` in state
:math:`s_t`.  The expectation is over the new policy because we're using it
to get to :math:`s_t, a_t`, at which point we're then using the old policy's
`Q-function <eq-12_>`__ and `value function <eq-11_>`__ to estimate the
future (and thus don't need an expectation over the old distribution).

Notice from `Table 4 <table-4_>`__ that :math:`J_0 = J(\pi)`.  As we let
:math:`t` go to infinity, :math:`J_t` approaches :math:`J(\pi')`.  So when
we sum up the differences in `Equation 49 <eq-49_>`__, all the intermediate
:math:`J_t` terms cancel out:

.. math::
    :name: eq-50

    J(\pi') - J(\pi) &= \sum_{t=0}^\infty (J_{t+1} - J_t) \\
                     &= \sum_{t=0}^\infty \gamma^t E_{\tau\sim p_{\pi'}}\big[A^\pi(s_t, a_t)\big] && \href{#eq-49}{\text{One-step performance difference}}\\
                     &= E_{\tau\sim p_{\pi'}}\big[\sum_{t=0}^\infty \gamma^t A^\pi(s_t, a_t)\big] \\ 
                     \tag{50}

`Equation 50 <eq-50_>`__ is one of the forms of the `performance difference lemma <eq-47_>`__. Here we
see why our expectation is over the new policy but we use the old policy's
advantage function.  In this derivation, it stems from the fact that we're
summing the performance difference at each time step of switching from the old
policy to the new policy.  Alternatively, you can also derive `Equation 50 <eq-50_>`__
directly using `Equation 48 <eq-48_>`__ and some manipulation.  I'll leave
that as an exercise (or for your LLM to solve).

The expectation in `Equation 50 <eq-50_>`__ is still with respect to the entire trace so
we're going to have to expand and simplify just like we did for the
`policy gradient theorem <pg-theorem_>`__:

.. math::
    :name: eq-51

    J(\pi') - J(\pi) &= E_{\tau\sim p_{\pi'}}\big[\sum_{t=0}^\infty \gamma^t A^\pi(s_t, a_t)\big] \\ 
        &= \sum_{t=0}^\infty \gamma^t \sum_s P^{\pi'}_t(s) \sum_a \pi'(a|s) A^\pi(s,a) \\
        &= \sum_s \big(\sum_{t=0}^\infty \gamma^t P^{\pi'}_t(s)\big) \sum_a \pi'(a|s) A^\pi(s,a) \\
        &= \sum_s \big(\frac{d^{\pi'}(s)}{1-\gamma}\big)\sum_a \pi'(a|s) A^\pi(s,a) && \href{#eq-20}{\text{Discounted state distribution}}\\
        &= \frac{1}{1-\gamma}E_{s\sim d^{\pi'}, a\sim\pi'(\cdot|s)}[A^\pi(s,a)] \\
                     \tag{51}

Similar to the `policy gradient theorem <pg-theorem_>`__, we used the definition of the
`normalized discounted state visitation distribution <eq-20_>`__ :math:`d^{\pi'}(s)` to
arrive at the standard form for the `performance difference lemma <eq-47_>`__.
The whole point of showing this lemma is that we're going to define a new
`surrogate objective <cpi_>`__ that *approximately* maximizes `this quantity <eq-51_>`__, ensuring
that our new policy is maximizing the incremental performance compared to the old policy.

.. _cpi:

Conservative Policy Iteration (CPI) Surrogate Objective
-------------------------------------------------------

The keen observer will notice that we can't use the
`performance difference lemma <eq-47_>`__ directly as an objective function.  Writing down what we would ideally like
to maximize as our objective:

.. math::
   :name: eq-52

   \max_{\theta} \frac{1}{1-\gamma}E_{s\sim d^{\pi_{new}}, a\sim\pi_{new}(\cdot|s)}[A^{\pi_{old}}(s,a)]
      \qquad \text{where }\pi_{new} = \pi_\theta \tag{52}

The first issue is that the `expectation <eq-52_>`__ samples states from the *new policy* whereas
the whole point of PPO is to re-use sampled data from the *old policy*.  So
this is the first approximation we're going to use: we'll assume the 
`normalized discounted state visitation distribution <eq-20_>`__ of the old policy is similar to that of the new one:

.. math::
   :name: eq-53

   d^{\pi_{new}} \approx d^{\pi_{old}} \tag{53}

The second issue is that the actions are still drawn from the new policy, which
again we don't have yet.  This we can fix exactly with
`importance sampling <https://en.wikipedia.org/wiki/Importance_sampling>`__ (see `Equation 3 <eq-3_>`__).
Putting these two together, we get:

.. math::
   :name: eq-54

   J(\pi_{new}) - J(\pi_{old}) &= \frac{1}{1-\gamma}E_{s\sim d^{\pi_{new}}, a\sim\pi_{new}(\cdot|s)}[A^{\pi_{old}}(s,a)] \\
   &\approx \frac{1}{1-\gamma}E_{s\sim d^{\pi_{old}}, a\sim\pi_{new}(\cdot|s)}[A^{\pi_{old}}(s,a)] && \href{#eq-53}{\text{State distribution approximation}} \\
   &= \frac{1}{1-\gamma}E_{s\sim d^{\pi_{old}}}\big[\sum_a \pi_{new}(a|s)A^{\pi_{old}}(s,a)\big] \\
   &= \frac{1}{1-\gamma}E_{s\sim d^{\pi_{old}}}\big[
        \sum_a \pi_{old}(a|s) \frac{\pi_{new}(a|s)}{\pi_{old}(a|s)}A^{\pi_{old}}(s,a)
    \big] && \href{#eq-3}{\text{Importance sampling}} \\
   &= \frac{1}{1-\gamma}E_{s\sim d^{\pi_{old}}, a\sim\pi_{old}(\cdot|s)}\big[
        \frac{\pi_{new}(a|s)}{\pi_{old}(a|s)}A^{\pi_{old}}(s,a)
    \big] \\
   \tag{54}

With all those modifications, we can take `Equation 54 <eq-54_>`__, use our estimated
advantage and drop the constant factor to get our new surrogate loss:

.. math::
   :name: eq-55

   \mathcal{L}^{CPI}(\theta) = E_{\pi_{old}}\big[\frac{\pi_{new}(a_t|s_t)}{\pi_{old}(a_t|s_t)}\hat{A}_t^{old}\big] \tag{55}

`This surrogate loss <eq-55_>`__ is sometimes called the **Conservative Policy
Iteration** (CPI) surrogate loss [KakadeLangford]_.

PPO-Clip
--------

To arrive at the PPO-Clip algorithm, we'll start with the `CPI loss <cpi_>`__ from
`Equation 55 <eq-55_>`__ along with its gradient, but label the `importance sampling ratio <eq-3_>`__ as
:math:`\rho_t(\theta)` (not to be confused with the
`discounted state visitation frequency <eq-20_>`__ :math:`\rho_\gamma^\pi(s)`):

.. math::
   :name: eq-56

   \mathcal{L}^{CPI}(\theta) &= E_{\pi_{old}}\big[\frac{\pi_{new}(a_t|s_t)}{\pi_{old}(a_t|s_t)}\hat{A}_t^{old}\big] = E_{\pi_{old}}[\rho_t(\theta) \hat{A}_t^{old}] && \text{where }
   \rho_t(\theta) = \frac{\pi_{new}(a_t|s_t)}{\pi_{old}(a_t|s_t)} \\ 
   \nabla \mathcal{L}^{CPI}(\theta) &= E_{\pi_{old}}\big[\frac{\hat{A}_t^{old}}{\pi_{old}(a_t|s_t)}\nabla \pi_{new}(a_t|s_t) \big]  \\ 
   &= E_{\pi_{old}}\big[\frac{\hat{A}_t^{old}}{\pi_{old}(a_t|s_t)}
   \pi_{new}(a_t|s_t) \nabla \log \pi_{new}(a_t|s_t) \big]  && \href{#eq-4}{\text{Log derivative trick}} \\
   &= E_{\pi_{old}}\big[\frac{\pi_{new}(a_t|s_t)}{\pi_{old}(a_t|s_t)} \hat{A}_t^{old}
    \nabla \log \pi_{new}(a_t|s_t) \big]  \\ 
   &= E_{\pi_{old}}\big[\rho_t(\theta) \hat{A}_t^{old} \nabla_\theta \log \pi_{new}(a_t|s_t) \big]  \\ 
   \tag{56}

The `gradient here <eq-56_>`__ has a familiar form matching all of our policy
gradient methods except with an additional :math:`\rho_t(\theta)` factor.  As we saw `before <cpi_>`__, this
attempts to maximize the `improvement <eq-47_>`__ from the new policy we're
learning over the old one using sampled data from the old policy.  The `key
assumption <eq-53_>`__ though is that the new policy is similar to the old
policy.  This is the motivation for PPO-clip: don't let the new policy stray
too far away from the current one.

The main idea is that we'll modify :math:`\mathcal{L^{CPI}}` such that a
favorable update for a given action (for a given sample) gets "clipped" so it
doesn't change our policy too much.  Conversely, let any unfavorable action pass unclipped
because we want to fully correct any poor behaviors of the new policy.  This is
most clearly laid out in `Table 5 <table-5_>`__, which shows the different
cases for each of the factors of `Eq. 56 <eq-56_>`__.  Note that PPO-clip only
gives us a weak guarantee of being a lower bound on the `unclipped surrogate <eq-55_>`__.

.. list-table:: **Table 5: How PPO-Clip handles changes in action probability**
   :name: table-5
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
       We wish to clip how much the new policy increases this good action by
       :math:`(1 + \epsilon)\hat{A}_t`.
   * - :math:`\hat{A}_t < 0`
     - **Favorable.** A bad action becomes less likely.
       We want to clip how much the new policy downweights this bad action by
       :math:`(1 - \epsilon)\hat{A}_t`.
     - **Unfavorable.** A bad action becomes more likely.
       Use the original penalty without any clipping.

Putting this all together, we can come up with an expression for the PPO-clip
loss and its gradient:

.. math::
   :name: eq-57

   \mathcal{L}^{CLIP} &= E[min(\rho_t(\theta)\hat{A}_t^{old},
        clip(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t^{old})] \\
   \nabla_\theta \mathcal{L}^{CLIP} &= E \big[
        I_t(\theta) \rho_t(\theta) \hat{A}_t^{old} \nabla_\theta \log \pi_\theta(a_t | s_t)
    \big] \\
    \tag{57}

where :math:`I_t(\theta)` is zero in the two favorable cases in `Table 5 <table-5_>`__.
That's when this sample stops contributing to the gradient of the clipped
objective.  Otherwise :math:`I_t(\theta)=1` and we get the usual
`CPI gradient <eq-56_>`__ for that sample (ignoring the corners of the clip).

The pseudocode is shown in `Algorithm 6 <algorithm-6_>`__.  A few things to notice.  First, we can
gather data and pre-compute a bunch of values to reuse later during the
"rollout" where we use the same batch of data multiple times.  Next,
the first PPO-clip update in the inner loop is identical to not using PPO
because :math:`\pi_{new} = \pi_{old}` so :math:`\rho_t=1`.  It's the subsequent
updates that could lead to large gradient updates and we want to clip.
Last, we can combine PPO-clip with any of the previous methods we talked about.
The pseudocode combines it with `A2C <a2c_>`__, `GAE <gae_>`__, and `entropy regularization <Entropy Regularization_>`__ (a typical
combination).  For the most part, PPO-clip is orthogonal to the other methods.
In the end, the final algorithm isn't too complicated but that's only after going
through a bunch of theory to get to such a simple computation.

.. _algorithm-6:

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
Recall that our `original aim <ppo_>`__ with clipping was to ensure that :math:`\pi_{new}`
didn't stray too far from :math:`\pi_{old}` as we re-used data.  The clipping
helps, of course, but doesn't guarantee anything.  In `Algorithm 6 <algorithm-6_>`__, we do a fixed
number of epochs on each batch of data.  It's possible the clipped steps still lead
us too far.  We can do better by having an early stopping condition.

.. _kl-stopping:

The **KL-divergence-based early stopping criterion** monitors the average KL
divergence between the original policy :math:`\pi_{old}` and the new one
:math:`\pi_{new}`:

.. math::
    :name: eq-58

    D_{KL}(\theta_{old},\theta)
        &= E_{s_t}\big[D_{KL}(\pi_{old}(\cdot|s_t)\,\|\,\pi_\theta(\cdot|s_t))\big] \\
        &= E_{s_t}\Big[\sum_a \pi_{old}(a|s_t)\log\frac{\pi_{old}(a|s_t)}{\pi_\theta(a|s_t)}\Big]
            && \href{#eq-43}{\text{Definition of KL divergence}} \\
        &= E_{s_t}\Big[E_{a_t\sim\pi_{old}(\cdot|s_t)}
           \Big[\log\frac{\pi_{old}(a_t|s_t)}{\pi_\theta(a_t|s_t)}\Big]\Big] \\
        &= E_{s_t}\Big[E_{a_t\sim\pi_{old}(\cdot|s_t)}[-\log\rho_t(\theta)]\Big]
            && \href{#eq-56}{\text{Probability ratio}} \\
        &\approx -\frac{1}{B}\sum_{i=1}^{B}\log\rho_i(\theta)
            && \href{#eq-2}{\text{Monte Carlo estimator}}
        \tag{58}

`Equation 58 <eq-58_>`__ is relatively easy to implement since we have :math:`\rho_t` `already computed <eq-56_>`__.
Typical threshold values might be around :math:`0.01` [OpenAI]_.

.. _adv-normalization:

The other implementation trick is **advantage normalization**.  We take a
batch (or minibatch) :math:`\mathcal B` of :math:`B` samples and standardize
the advantages to have zero mean and (approximately) unit variance:

.. math::
    :name: eq-59

    \tilde{A}_t = \frac{\hat{A}_t^{old} - \mu_{\mathcal B}}{\sigma_{\mathcal B} + \epsilon_{norm}} \tag{59}

where :math:`\mu_{\mathcal B}` and :math:`\sigma_{\mathcal B}` are the mean
and standard deviation of the estimated advantages in the batch.  As usual,
:math:`\epsilon_{norm}` is a small number to avoid blowups.  This only
changes the actor update.  We still use the original advantages to compute
the `value targets <algorithm-6_>`__.

So what does that look like for PPO?  We just substitute the
`normalized advantage <eq-59_>`__ for :math:`\hat{A}_t^{old}` in the
`PPO-clip objective <eq-57_>`__.  Writing
:math:`\bar\rho_t = \operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)`
to save some space, we get:

.. math::
   :name: eq-60

   \mathcal{L}^{CLIP}_{norm}(\theta)
     &= E_{\mathcal B}\big[\min(\rho_t(\theta)\tilde A_t,\ \bar\rho_t\tilde A_t)\big] \\
     &= \frac{1}{\sigma_{\mathcal B}+\epsilon_{norm}}
        E_{\mathcal B}\Big[\min\Big(
        \rho_t(\theta)(\hat A_t^{old}-\mu_{\mathcal B}),
        \bar\rho_t(\hat A_t^{old}-\mu_{\mathcal B})\Big)\Big]
        \tag{60}

Subtracting :math:`\mu_{\mathcal B}` looks a lot like adding an
`additional baseline <baseline_>`__, but it's not exactly the same
since the current batch sample (which contains rewards into future steps)
doesn't satisfy the assumptions we made in `Equation 27 <eq-27_>`__ but
does make some intuitive sense.
The factor :math:`1/(\sigma_{\mathcal B}+\epsilon_{norm})` is a bit like
dynamically adjusting the learning rate.  This can help stabilize gradients
and make training less sensitive to reward magnitudes.  This is particularly
important in RL because the distribution of the training data can change on
every outer loop.  This may lead to large fluctuations in the magnitude of advantage
estimates, and thus policy gradients, potentially destabilizing training.
The generalized benefit of advantage normalization isn't super clear as
evidenced in [Andrychowicz]_.


Experiments
===========

With the help of my AI agents, I was able to implement a couple of classic
problems in reinforcement learning below: `CartPole <cartpole_>`__ and `Lunar Lander <lunar-lander_>`__.
Each has an interactive HTML page (embedded below).  I'm plotting the
undiscounted scores.

The first tab shows the learning curve of the algorithms that were run, and
the second shows a couple of examples of the actual run with selectors for
where in the training it happens.  I've added some commentary to each below.

.. _cartpole:

CartPole: Learning Curves and Episode Playback
----------------------------------------------

.. raw:: html

    <iframe src="/files/rl-math/cartpole.html"
            title="CartPole learning curves and episode playback"
            width="100%" height="550" loading="lazy"
            style="border:0;max-width:100%;"></iframe>

`Open the CartPole figure separately </files/rl-math/cartpole.html>`__.

Looking at the learning curves, we can see many of the policy gradient methods
are able to max out the score (500) by keeping the pole up the whole time.
The `REINFORCE <reinforce_>`__ methods weren't able to do so well, likely because there is too
much noise, while all the others eventually were able to reach the max score.

If you click on "Show seed SD" to show the runs across seeds, you'll see
that `PPO-clip <PPO-Clip_>`__ has one of the lowest per-seed standard deviations as it ramps up.
You'll also notice the curve looks smoother than the others.  This is as
expected and practically one of the reasons why it's so popular compared to the
other non-clipped methods.  The `PPO-clip <PPO-Clip_>`__ in this problem used `KL early stopping <kl-stopping_>`__
but not `advantage normalization <adv-normalization_>`__.

.. _lunar-lander:

Lunar Lander: Learning Curves and Episode Playback
--------------------------------------------------

.. raw:: html

    <iframe src="/files/rl-math/lunar.html"
            title="Lunar Lander learning curves and episode playback"
            width="100%" height="550" loading="lazy"
            style="border:0;max-width:100%;"></iframe>

`Open the Lunar Lander figure separately </files/rl-math/lunar.html>`__.

We can see that Lunar Lander is a harder problem compared to `CartPole <cartpole_>`__.
`PPO-clip <PPO-Clip_>`__ really shines here, both learning faster and reaching
a higher score.  At the last checkpoint the average scores were about 235
for `PPO-clip <PPO-Clip_>`__, 162 for `GAE <gae_>`__ and -60 for
`REINFORCE with a baseline <baseline_>`__.  If you go to the "Episode time"
tab and pick "Final" under "Training snapshot", you'll see the lander crash in
the `REINFORCE <baseline_>`__ examples, while it lands very quickly and smoothly
in the `PPO <ppo_>`__ examples.

The `PPO-clip <PPO-Clip_>`__ implementation used both `KL early stopping <kl-stopping_>`__
and `advantage normalization <adv-normalization_>`__.  One difference from
`Algorithm 6 <algorithm-6_>`__ is that for Lunar Lander each actor update
omitted the :math:`\gamma^t` factor.  The intuition here is that the landing
is one of the most important parts, so we want to make sure we fully utilize
those updates which are typically at the end of an episode.  We still used
:math:`\gamma` to discount future rewards in the advantage calculation, though.  Some other
tuning (that my agent suggested) was also needed.  That included:

* **Longer planning horizons**: Raising :math:`\gamma` from :math:`0.99` to
  :math:`0.999` for all methods, and `GAE <gae_>`__/`PPO <ppo_>`__
  :math:`\lambda` from :math:`0.95` to :math:`0.98`.
* **A revised PPO setup**: Increased rollout length from **128 to 1,024 steps
  per environment** across 16 environments, shrank minibatches from **256 to
  64**, and changed the actor learning rate from a constant **0.001** to
  **0.0003 decaying linearly to zero**. We also added an
  `entropy bonus <Entropy Regularization_>`__ with coefficient **0.01**.
* **Smaller REINFORCE batches.** We went from **16 to 4 complete episodes** per
  update batch so the `Monte Carlo baseline method <baseline_>`__ could update sooner.

As mentioned, RL problems can be finicky and so even this relatively easy
problem still requires a decent amount of tuning.


.. _appendix-a:

Appendix A: Policy Gradient Theorem - Replacing :math:`R(\tau)` with :math:`G_t`
================================================================================

From `Equation 8 <eq-8_>`__, we have:

.. math::
   :name: eq-a-1

   R(\tau) &= \sum_{k=0}^{T-1} \gamma^k r_k \\
   &= \sum_{k=0}^{t-1} \gamma^k r_k + \sum_{k=t}^{T-1} \gamma^k r_k \\
   &= \sum_{k=0}^{t-1} \gamma^k r_k + \gamma^t G_t \\
   \tag{A.1}

The extra :math:`\gamma^t` factor is needed because our `definition <eq-7_>`__ of :math:`G_t`
starts discounting from time :math:`t`, not from :math:`t=0`.
Using `Equation A.1 <eq-a-1_>`__, the expectation leading up to the `Policy Gradient Theorem <pg-theorem_>`__ becomes:

.. math::
   :name: eq-a-2

   E[R(\tau)\nabla_\theta \log \pi_\theta (a_t|s_t)] &=
   E[\big(\sum_{k=0}^{t-1} \gamma^k r_k \big)\nabla_\theta \log \pi_\theta (a_t|s_t)] +
   E[\gamma^t G_t \nabla_\theta \log \pi_\theta (a_t|s_t)] \\
   \tag{A.2}

The `second term <eq-a-2_>`__ is our desired result so we just need to show that
the `first term <eq-a-2_>`__ is zero. For a given :math:`t`, let's define the trajectory that
came before it as :math:`H_t=(s_0,a_0,r_0, \ldots, s_t)`.  Then, we'll
apply the law of iterated expectations to get our results:

.. math::
   :name: eq-a-3

   E[\big(\sum_{k=0}^{t-1} \gamma^k r_k \big)\nabla_\theta \log \pi_\theta (a_t|s_t)]
   &= E\Big[E[\big(\sum_{k=0}^{t-1} \gamma^k r_k \big)\nabla_\theta \log \pi_\theta (a_t|s_t)\mid H_t]\Big] \\
   &= E\Big[\big(\sum_{k=0}^{t-1} \gamma^k r_k \big)E[\nabla_\theta \log \pi_\theta (a_t|s_t)\mid H_t]\Big] && \text{past rewards fixed at time }t \\
   &= E\Big[\big(\sum_{k=0}^{t-1} \gamma^k r_k \big)\big(\sum_a  \pi_\theta(a|s_t)\nabla_\theta \log \pi_\theta (a|s_t)\big)\Big] && \text{average over actions given }H_t \\
   &= E\Big[\big(\sum_{k=0}^{t-1} \gamma^k r_k \big)\big(\sum_a  \nabla_\theta \pi_\theta (a|s_t)\big)\Big] && \href{#eq-4}{\text{Log derivative trick}} \\
   &= E\Big[\big(\sum_{k=0}^{t-1} \gamma^k r_k \big)\big(\nabla_\theta \sum_a \pi_\theta (a|s_t)\big)\Big] \\
   &= E\Big[\big(\sum_{k=0}^{t-1} \gamma^k r_k \big)\big(\nabla_\theta 1 \big)\Big] && \pi_\theta \text{ is a probability distribution over }a \\
   &= E\Big[\big(\sum_{k=0}^{t-1} \gamma^k r_k \big)\big(0 \big)\Big] \\
   &= 0 \\
   \tag{A.3}

Plugging `Equation A.3 <eq-a-3_>`__ back into `Equation A.2 <eq-a-2_>`__ gets us to the expression as required.

.. math::
   :name: eq-a-4

   E[R(\tau)\nabla_\theta \log \pi_\theta (a_t|s_t)] &=
   E[\big(\sum_{k=0}^{t-1} \gamma^k r_k \big)\nabla_\theta \log \pi_\theta (a_t|s_t)] +
   E[\gamma^t G_t \nabla_\theta \log \pi_\theta (a_t|s_t)] \\
   E[R(\tau)\nabla_\theta \log \pi_\theta (a_t|s_t)] &= E[\gamma^t G_t \nabla_\theta \log \pi_\theta (a_t|s_t)] && \href{#eq-a-3}{\text{Past rewards give zero expected update}} \\
   \tag{A.4}

References
==========

.. [Lambert] Nathan Lambert, "`Reinforcement Learning from Human Feedback <https://rlhfbook.com/course>`__", 2026.

.. [Schulman] Schulman, J., Moritz, P., Levine, S., Jordan, M., and Abbeel, P. “`High-Dimensional Continuous Control Using Generalized Advantage Estimation <https://arxiv.org/abs/1506.02438>`__.” arXiv preprint arXiv:1506.02438, 2015.

.. [Sutton] Sutton, R. S., and Barto, A. G. (2018). `Reinforcement Learning: An Introduction <https://mitpress.mit.edu/9780262039246/reinforcement-learning/>`__, 2nd ed.

.. [OpenAI] Josh Achiam, `Spinning Up in Deep RL <https://spinningup.openai.com/en/latest/>`__, OpenAI, 2018.  See the `PPO implementation <https://spinningup.openai.com/en/latest/algorithms/ppo.html>`__.

.. [SuttonPG] Sutton, R. S., McAllester, D. A., Singh, S. P., and Mansour, Y. (1999). `Policy Gradient Methods for Reinforcement Learning with Function Approximation <https://proceedings.neurips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html>`__. Advances in Neural Information Processing Systems 12.

.. [Williams] Williams, R. J. (1992). `Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning <https://link.springer.com/article/10.1007/BF00992696>`__. Machine Learning, 8, 229–256.

.. [WuBaseline] Wu, C., Rajeswaran, A., Duan, Y., Kumar, V., Bayen, A. M., Kakade, S., Mordatch, I., and Abbeel, P. (2018). `Variance Reduction for Policy Gradient with Action-Dependent Factorized Baselines <https://arxiv.org/abs/1803.07246>`__. ICLR. See `Appendix A <https://arxiv.org/pdf/1803.07246#page=11>`__.

.. [WuA2C] Wu, Y., Mansimov, E., Liao, S., Radford, A., and Schulman, J. (2017). `OpenAI Baselines: ACKTR & A2C <https://openai.com/index/openai-baselines-acktr-a2c/>`__. OpenAI.

.. [Mnih] Mnih, V., Badia, A. P., Mirza, M., Graves, A., Lillicrap, T., Harley, T., Silver, D., and Kavukcuoglu, K. (2016). `Asynchronous Methods for Deep Reinforcement Learning <https://proceedings.mlr.press/v48/mniha16.html>`__. ICML, 1928–1937.

.. [PPOPaper] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. (2017). `Proximal Policy Optimization Algorithms <https://arxiv.org/abs/1707.06347>`__. arXiv:1707.06347.

.. [SchulmanTRPO] Schulman, J., Levine, S., Abbeel, P., Jordan, M., and Moritz, P. (2015). `Trust Region Policy Optimization <https://proceedings.mlr.press/v37/schulman15.html>`__. ICML, 1889–1897.

.. [KakadeLangford] Kakade, S., and Langford, J. (2002). `Approximately Optimal Approximate Reinforcement Learning <https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf>`__. ICML.

.. [Engstrom] Engstrom, L., Ilyas, A., Santurkar, S., Tsipras, D., Janoos, F., Rudolph, L., and Madry, A. (2020). `Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO <https://arxiv.org/abs/2005.12729>`__. ICLR. See `Table 2 <https://arxiv.org/pdf/2005.12729#page=7>`__.

.. [Andrychowicz] Andrychowicz, M., Raichuk, A., Stańczyk, P., Orsini, M., Girgin, S., Marinier, R., Hussenot, L., Geist, M., Pietquin, O., Michalski, M., Gelly, S., and Bachem, O. (2020). `What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study <https://arxiv.org/abs/2006.05990>`__. See `choice C67 <https://arxiv.org/pdf/2006.05990#page=6>`__.


Notes
=====

.. [#] I've also been debating the value of writing these posts given that everything here can be easily reproduced by an LLM (which in fact I have used to learn more about this subject).  But I ended up deciding to write it for a couple of reasons: (1) It's helpful for me to digest what I've learned and take time to try to explain it again a la the `Feynman technique <https://en.wikipedia.org/wiki/Learning_by_teaching>`__, (2) I think it's still pedagogically useful to curate core ideas for posterity.  Besides, who else will feed the LLMs with raw unfiltered human text?  We can't let the LLMs just be trained on "junk data" from Twitter (aka X) and Reddit users.
.. [#] I know, I know, action :math:`A_t` and advantage :math:`A^\pi` both use the same letter but that's the convention, and usually it's easy to understand the difference from context.
.. [#] Much of `this section <Policy Gradients_>`__ was derived from Nathan Lambert's `RL lecture <https://www.youtube.com/watch?v=K_Sj_-1BUMM>`__ from his RLHF course [Lambert]_.  Watching his lecture inspired me to dig deeper into the math to understand it all in detail.  As I usually do, I expanded on it a bit to present it in a way that answers questions that I had along the way.
