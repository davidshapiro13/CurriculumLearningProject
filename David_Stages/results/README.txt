David stages: results appear here after the experiment completes.

Run from the parent of CurriculumLearningProject:
  CurriculumLearningProject/.venv/bin/python -m CurriculumLearningProject.curriculum_experiment run --output CurriculumLearningProject/David_Stages

Budget: 10,000 episodes per curriculum level (80,000 total), then 80,000
episodes on the final stage from scratch. One seed. Each curriculum level
initializes from the preceding level's best-distance policy and normalization.
Progression is fixed-budget, not success-based.

Comparison figures:
  comparison_learning_curves.png
  comparison_asymptotic_performance.png
  comparison_time_to_threshold.png
  comparison.json

Per-level charts and metrics are copied into results/level_0 through level_7
and results/hardest_fresh. Original charts are also in each level folder.
Videos are in David_Stages/level_N/seed_0_video.mp4 and
David_Stages/hardest_fresh/seed_0_video.mp4.

Asymptotic performance is an estimate from the final 10% of each phase.
Time to threshold is the first evaluation at >=80% success, measured in
environment steps (episode counts are also saved in the metrics). Unreached
thresholds are labeled, not treated as successes. The comparison includes
both final-stage-only and pretraining-inclusive step counts.
Final-stage learning curves include pretraining episodes on the x-axis;
the curriculum curve begins only when final-stage training starts.

Retry videos without retraining:
  CurriculumLearningProject/.venv/bin/python -m CurriculumLearningProject.curriculum_experiment videos --output CurriculumLearningProject/David_Stages

Rebuild reports after completed training:
  CurriculumLearningProject/.venv/bin/python -m CurriculumLearningProject.curriculum_experiment report --output CurriculumLearningProject/David_Stages

Video failures are logged in each level folder and do not discard training.
Training folders must be new; interrupted training is not resumable.
