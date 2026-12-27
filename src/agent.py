import numpy as np


class SurveillanceAgent:

    def __init__(self, rooms, temperature=1.0):

        self.rooms = list(rooms)

        if temperature <= 0:
            raise ValueError("Temperature must be positive")

        self.temperature = temperature

        # One parameter per room
        self.theta = np.zeros(len(self.rooms))

    def get_probabilities(self):

        # Apply temperature
        z = self.theta / self.temperature

        # Numerical stability
        z = z - np.max(z)

        # Calculate Softmax
        exp_z = np.exp(z)

        probabilities = exp_z / np.sum(exp_z)

        return probabilities
    
    def select_action_with_info(self):
        probabilities = self.get_probabilities()

        action_index = np.random.choice(
            len(self.rooms),
            p=probabilities
        )

        selected_room = self.rooms[action_index]

        return selected_room, action_index, probabilities.copy()


    def update_policy(self, trajectory, returns, learning_rate):
        gradient = np.zeros_like(self.theta)

        for (action_index, probabilities), G in zip(trajectory, returns):
            one_hot = np.zeros(len(self.rooms))
            one_hot[action_index] = 1

            gradient += (G / self.temperature) * (
                one_hot - probabilities
            )

        self.theta += learning_rate * gradient
    
    
    def update_batch(self, batch, learning_rate):

        batch_gradient = np.zeros_like(self.theta)

        for trajectory, episode_reward in batch:

            episode_gradient = np.zeros_like(self.theta)

            for action_index, probabilities in trajectory:

                one_hot = np.zeros(len(self.rooms))
                one_hot[action_index] = 1

                episode_gradient += (
                    one_hot - probabilities
                ) / self.temperature

            batch_gradient += episode_gradient * episode_reward

        # Average the gradients
        batch_gradient /= len(batch)
        
        # Gradient ascent
        self.theta += learning_rate * batch_gradient
    
    def visualize_policy(self, rows, cols):

        import matplotlib.pyplot as plt
        import numpy as np

        probabilities = self.get_probabilities()

        # Convert probabilities into museum grid
        heatmap = np.array(probabilities).reshape(rows, cols)

        plt.figure(figsize=(7, 6))

        plt.imshow(
            heatmap,
            cmap="YlOrRd",
            interpolation="nearest"
        )

        plt.colorbar(label="Selection Probability")

        plt.title("Surveillance Policy")

        for r in range(rows):
            for c in range(cols):

                room = r * cols + c

                plt.text(
                    c, r,
                    f"Room {room}\n{heatmap[r, c]:.2%}",
                    ha="center",
                    va="center",
                    color="black"
                )

        plt.show()

        
        
