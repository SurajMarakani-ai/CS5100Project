import os
import tensorflow.keras as keras
from tensorflow.keras.layers import Dense


class ActorCriticNetwork(keras.Model):
    def __init__(self, n_actions, fc1_dims=1024, fc2_dims=512,
                 name='actor_critic', chkpt_dir='tmp/actor_critic',
                 fc3_dims=None, hidden_dims=None):

        super(ActorCriticNetwork, self).__init__()

        # Keeps your existing fc1/fc2/fc3 calls working.
        if hidden_dims is None:
            hidden_dims = [fc1_dims, fc2_dims]

            if fc3_dims is not None:
                hidden_dims.append(fc3_dims)

        self.hidden_dims = tuple(hidden_dims)
        self.n_actions = n_actions
        self.model_name = name
        self.checkpoint_dir = chkpt_dir
        self.checkpoint_file = os.path.join(
            self.checkpoint_dir, name + '_ac.weights.h5'
        )

        # Each number creates one hidden layer.
        self.hidden_layers = []

        for size in self.hidden_dims:
            self.hidden_layers.append(
                Dense(size, activation='relu')
            )

        # Critic output: one state value.
        self.v = Dense(1, activation=None)

        # Actor output: probability of each action.
        self.pi = Dense(n_actions, activation='softmax')

    def call(self, state):
        value = state

        for layer in self.hidden_layers:
            value = layer(value)

        v = self.v(value)
        pi = self.pi(value)

        return v, pi


def get_nn(n_actions, fc1_dims=1024, fc2_dims=512,
           fc3_dims=None, hidden_dims=None):
    return ActorCriticNetwork(n_actions, fc1_dims, fc2_dims, fc3_dims=fc3_dims, hidden_dims=hidden_dims)