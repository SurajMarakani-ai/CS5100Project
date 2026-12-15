import numpy as np
import tensorflow as tf

from tensorflow.keras.optimizers import Adam
import tensorflow_probability as tfp
from nn import ActorCriticNetwork

from paper_model import CASE3_EDGES, STANDARD_ACTIONS # this gets states and actions produced (sim?)



# need exploration part of q learning so defining greedy algorithm to get random choice out of best action to explore
def greedy(v, random):
    # v is an input vector of values in row
    best = np.max(v)

#       File "/Users/jarus/Downloads/CS5100_Actor_Critic/run_q.py", line 218, in <module>
#     main()
#     ~~~~^^
#   File "/Users/jarus/Downloads/CS5100_Actor_Critic/run_q.py", line 179, in main
#     history = train(agent, args, view)
#   File "/Users/jarus/Downloads/CS5100_Actor_Critic/run_q.py", line 79, in train
#     action = agent.choose_action(
#         state_index(observation), operation="train",
#         eps=agent.epsilon, random=action_rng,
#     )
#   File "/Users/jarus/Downloads/CS5100_Actor_Critic/agents.py", line 64, in choose_action

    # find action that has the best value and take that action greedily like we learned in class
    best_actions = []
    # for i, value in range(len(v)):
    for i, value in enumerate(v):
        if value == best:
            best_actions.append(i)

    # greedily randomly pick actions
    return int(random.choice(best_actions))

#q learning class  and setting each parameter on initial wiht learning rate 0.2 and discount as 0.7
class QLearningAgent:
    def __init__(
        self,
        gamma=0.7,
        epsilon=0.1,
        seed=0,
        learning_rate=0.2
    ):

        self.gamma = gamma  # How much future rewards matter.
        self.epsilon = epsilon  # Probability of exploring.
        self.learning_rate = learning_rate  # Initial update size.

        self.random = np.random.default_rng(seed)  # Reproducible randomness.

        numstates = len(CASE3_EDGES) + 1  # 19 boundaries create 20 bins.
        numactions = len(STANDARD_ACTIONS)  # There are 20 available actions.

        # Initially, every state-action value is zero. this table holds alll initial q values
        self.table = np.zeros((numstates, numactions))

    def choose_action(self, obs, operation, eps , random = None):   
        
        # eps needed to break ties code didnt work without it eps produces number between 0 and 1 and compares it against epsilon to see where needs to eplore or eploit
        #the paper uses this to explore
        if eps == None:
            eps = self.eps

        epsilon = self.epsilon
        explore = True

        # initial decide to eplore or exploint
        if explore == False:
            eps = 0.0

    #   take random action if its greater tahan epsilon otehrwise explore. this is the threshold between exploration and exploitation
        if epsilon > 0 and random.random() < epsilon:
            # tablee shape gives all actions and chooses random action for exploration
            return int(random.integers(self.table.shape[1]))

        state = obs
#       otherwise take max acation using greedy function defined this is exploitation
        return greedy(self.table[state], random)

    def learn(self, v, action, reward, vplusone, term, episode = 1):

        state = v
        next_state = vplusone

        # if terminal state then no update else update table future values based on next sttate values
        if term:
            next_v = 0.0
        else:
            next_v = np.max(self.table[next_state])

        target = reward + self.gamma*next_v
        alpha = 0.5

        # current value at action
        current_v = self.table[state,action]

        # TD error
        td = target - current_v

        self.table[state,action]= current_v + alpha*td

class ActorCriticAgent:

#         main()
#     ~~~~^^
#   File "/Users/jarus/Downloads/CS5100_Actor_Critic/run_ac.py", line 241, in main
#     check_agent(args)
#     ~~~~~~~~~~~^^^^^^
#   File "/Users/jarus/Downloads/CS5100_Actor_Critic/run_ac.py", line 74, in check_agent
#     agent = make_agent(args)
#   File "/Users/jarus/Downloads/CS5100_Actor_Critic/run_ac.py", line 50, in make_agent
#     return ActorCriticAgent(alpha=args.learning_rate, gamma=args.gamma,
#                            n_actions=N_ACTIONS, fc1_dims=args.fc1, fc2_dims=args.fc2)
# TypeError: ActorCriticAgent.__init__() got an unexpected keyword argument 'fc1_dims'
    def __init__(self,alpha = 0.0003, gamma = 0.99, n_actions = 20, fc1_dims = 1024, fc2_dims=512):
        self.gamma = gamma
        self.n_actions = n_actions
        self.action = None
        self.action_space = [i for i in range(self.n_actions)]

# File "/Users/jarus/Downloads/CS5100_Actor_Critic/agents.py", line 125, in __init__
#     self.actor_critic = ActorCriticAgent(n_actions=n_actions, fc1_dims= fc1_dims, fc2_dims=fc2_dims)
#                         ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#   File "/Users/jarus/Downloads/CS5100_Actor_Critic/agents.py", line 125, in __init__
#     self.actor_critic = ActorCriticAgent(n_actions=n_actions, fc1_dims= fc1_dims, fc2_dims=fc2_dims)
#                         ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#   File "/Users/jarus/Downloads/CS5100_Actor_Critic/agents.py", line 125, in __init__
#     self.actor_critic = ActorCriticAgent(n_actions=n_actions, fc1_dims= fc1_dims, fc2_dims=fc2_dims)
        # self.actor_critic = ActorCriticAgent(n_actions=n_actions, fc1_dims= fc1_dims, fc2_dims=fc2_dims)#creating agent within agent hitting max recursion
        self.actor_critic = ActorCriticNetwork(n_actions=n_actions, fc1_dims= fc1_dims, fc2_dims=fc2_dims)

        self.actor_critic.compile(optimizer=Adam(learning_rate = alpha))

    def choose_action(self, observation):
        state = tf.convert_to_tensor([observation])
        _, probs = self.actor_critic(state)

        action_probabilities = tfp.distributions.Categorical(probs=probs)
        action = action_probabilities.sample()


        # action should be returned aas number not tensor cuz of error
#          File "/Users/jarus/Downloads/CS5100_Actor_Critic/run_ac.py", line 241, in main
#     check_agent(args)
#     ~~~~~~~~~~~^^^^^^
#   File "/Users/jarus/Downloads/CS5100_Actor_Critic/run_ac.py", line 84, in check_agent
#     assert int(agent.action) == action, "learn() needs the action just selected."
#            ~~~^^^^^^^^^^^^^^
#   File "/Users/jarus/Downloads/CS5100_Actor_Critic/.venv-q/lib/python3.13/site-packages/tensorflow/python/framework/ops.py", line 312, in __int__
#     return int(self._numpy())
# TypeError: only 0-dimensional arrays can be converted to Python scalars
        self.action = int(action.numpy()[0])


        return self.action


    def save_models(self):
        print('....saving.....')
        self.actor_critic.save_weights(self.actor_critic.checkpoint_file)

    def load_models(self):
        print('....loading models....')
        self.actor_critic.load_weights(self.actor_critic.checkpoint_file)

    def learn(self, state, reward, state_, done):
        state = tf.convert_to_tensor([state], dtype =tf.float32)
        state_ = tf.convert_to_tensor([state_], dtype= tf.float32)
        reward = tf.convert_to_tensor(reward,dtype=tf.float32)

        with tf.GradientTape(persistent=True) as tape:
            state_value, probs = self.actor_critic(state)
            state_value_, _ = self.actor_critic(state_)
            state_value = tf.squeeze(state_value)
            state_value_ = tf.squeeze(state_value_)

            action_probs = tfp.distributions.Categorical(probs = probs)
            log_prob = action_probs.log_prob(self.action)

            target = reward + self.gamma*state_value_*(1-int(done)) #asdasd

            target = tf.stop_gradient(target) #asdasd
            
            delta = target - state_value #asdasd
            # AssertionError: 
# Not equal to tolerance rtol=1e-07, atol=2e-06
# Critic gradient: detach the TD target AND actor delta.
# Mismatched elements: 1 / 1 (100%)
# Mismatch at index:
#  [0]: -4.59573221206665 (ACTUAL), -1.6 (DESIRED)
# Max absolute difference among violations: 2.99573221
# Max relative difference among violations: 1.87233263
#  ACTUAL: array([-4.59573
            actor_loss = -log_prob* tf.stop_gradient(delta)
            critic_loss = delta **2

            total_loss = actor_loss + critic_loss

            gradient = tape.gradient(total_loss, self.actor_critic.trainable_variables)
            self.actor_critic.optimizer.apply_gradients(zip(gradient, self.actor_critic.trainable_variables))