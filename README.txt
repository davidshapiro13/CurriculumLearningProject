Going the Distance: Curriculum Learning with Bipedal Motion
By Nicholas Adair, Grant Caile, & David Shapiro

First run `python -m pip install -r requirements.txt` to load needed packages into the environment

How to run the code:

Adjust any settings in config.py, rewards.py and environments.py

Then to run the code, simply run:

python \
  -m <PROJECT_FOLDER>.curriculum_experiment prepare \
  --output <FOLDER_TO_SAVE_IN> \
  --seeds <NUM_OF_SEEDS> \
  --episodes 10000 \
  --baseline-episodes 80000

python \
  -m <PROJECT_FOLDER>.curriculum_experiment run \
  --output <FOLDER_TO_SAVE_IN>
  --workers <NUM_OF_SEEDS>
  --baseline-workers <NUM_OF_SEEDS>

In the <FOLDER_TO_SAVE_IN>, you will find data from each level's runs
including a video of the run so you can see what it looked like.

To preview the environment, you can run Preview.command which will generate images of your environment in the previews folder