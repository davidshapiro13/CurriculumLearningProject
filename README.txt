Going the Distance: Curriculum Learning with Bipedal Motion
By Nicholas Adair, Grant Caile, & David Shapiro

This project uses Python 3.10.

Inside the project folder <PROJECT_FOLDER>, run: 

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

First run `python -m pip install -r requirements.txt` to load needed packages into the environment

How to run the code:

Adjust any settings in config.py, rewards.py and environments.py
including the TRAIN_SEED which sets the starting seed for the run.

Exit the folder with: cd ..

Then to run the code, simply run:

python \
  -m <PROJECT_FOLDER>.curriculum_experiment prepare \
  --output <FOLDER_TO_SAVE_IN> \
  --seeds <NUM_OF_SEEDS> \
  --episodes 10000 \
  --baseline-episodes 80000

python \
  -m <PROJECT_FOLDER>.curriculum_experiment run \
  --output <FOLDER_TO_SAVE_IN> \
  --workers <NUM_OF_SEEDS> \
  --baseline-workers <NUM_OF_SEEDS>

In the <FOLDER_TO_SAVE_IN>, you will find data from each level's runs
including a video of the run so you can see what it looked like.

To preview the environment, you can run Preview.command which will generate images of your environment in the previews folder