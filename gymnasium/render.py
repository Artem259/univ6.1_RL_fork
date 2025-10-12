import sys
import moviepy.editor as mp
import gymnasium as gym
from main import Policy
import torch
from gymnasium.wrappers import RecordVideo

torch.manual_seed(0) # set random seed

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model_file = sys.argv[1] if len(sys.argv) > 1 else "checkpoint_best.pth"
state_dict = torch.load(model_file)

policy = Policy()
policy.load_state_dict(state_dict)
policy = policy.to(device)

def show_smart_agent():
    env = gym.make('Acrobot-v1', render_mode="rgb_array")
    env = RecordVideo(env, video_folder="video", disable_logger=True)
    state, _ = env.reset()
    actions = []
    score = 0
    for t in range(1000):
        action, _ = policy.act(state)
        actions.append(action)
        env.render()
        state, reward, done, _, _ = env.step(action)
        score += reward
        if done:
            break
    print(f'Score: {score}')
    print(f'Actions: {actions}')

    env.close()

    with mp.VideoFileClip("video/rl-video-episode-0.mp4") as clip:
        clip.write_gif("animation.gif", logger=None)

if __name__ == '__main__':
    show_smart_agent()