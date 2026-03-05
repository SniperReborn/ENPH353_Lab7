import random
import pickle
import csv


class QLearn:
    def __init__(self, actions, epsilon, alpha, gamma):
        self.q = {}
        self.epsilon = epsilon  # exploration constant
        self.alpha = alpha      # discount constant
        self.gamma = gamma      # discount factor
        self.actions = actions

    def loadQ(self, filename):

        try:
            with open('my_q_table.pkl', 'rb') as f:
                self.q = pickle.load(f)
                print("Loaded file: {}".format(filename+".pickle"))

        except FileNotFoundError:
            print("No save file found.")

    def saveQ(self, filename):

        with open(filename + ".pickle", 'wb') as f:
            pickle.dump(self.q, f)
        
        with open(filename + ".csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["State", "Action", "Q_Value"])
            for (state, action), value in self.q.items():
                writer.writerow([state, action, value])

        print("Wrote to file: {}".format(filename+".pickle"))

    def getQ(self, state, action):
        '''
        @brief returns the state, action Q value or 0.0 if the value is 
            missing
        '''
        return self.q.get((state, action), 0.0)

    def chooseAction(self, state, return_q=False):
        '''
        @brief returns a random action epsilon % of the time or the action 
            associated with the largest Q value in (1-epsilon)% of the time
        '''
        # TODO: Implement exploration vs exploitation
        #    if we need to take a random action:
        #       * return a random action
        #    else:
        #       * determine which action has the highest Q value for the state 
        #          we are in.
        #       * address edge cases - what if 2 actions have the same max Q 
        #          value?
        #       * return the action with highest Q value
        #
        # NOTE: if return_q is set to True return (action, q) instead of
        #       just action

        # THE NEXT LINES NEED TO BE MODIFIED TO MATCH THE REQUIREMENTS ABOVE 

        if random.random() < self.epsilon:
            action = random.choice(self.actions)
        else:
            # @brief smart mode - retrieve the Q value for the given state and all the possible actions
            q_values = [self.getQ(state, a) for a in self.actions]
            # @brief find the smartest/most rewarding decision
            max_q = max(q_values)

            # @brief check if there are equally good choices. Then pick randomly from the best ones
            best_index_choices = [i for i, v in enumerate(q_values) if v == max_q]
            idx = random.choice(best_index_choices)
            action = self.actions[idx]
        if return_q:
            q = self.getQ(state, action)
            return action, q
        return action

    def learn(self, state1, action1, reward, state2):
        '''
        @brief updates the Q(state,value) dictionary using the bellman update
            equation
        '''
        # TODO: Implement the Bellman update function:
        #     Q(s1, a1) += alpha * [reward(s1,a1) + gamma* max(Q(s2)) - Q(s1,a1)]
        # 
        # NOTE: address edge cases: i.e. 
        # 
        # Find Q for current (state1, action1)
        # Address edge cases what do we want to do if the [state, action]
        #       is not in our dictionary?
        # Find max(Q) for state2
        # Update Q for (state1, action1) (use discount factor gamma for future 
        #   rewards)

        # THE NEXT LINES NEED TO BE MODIFIED TO MATCH THE REQUIREMENTS ABOVE
        current_Q = self.getQ(state1, action1)
        new_max_Q = max([self.getQ(state2, a) for a in self.actions])
        new_Q = current_Q + self.alpha * (reward + self.gamma * new_max_Q - current_Q)
        self.q[(state1, action1)] = new_Q
        self.q[(state1,action1)] = reward
