# Clinical XSkill Evaluation Summary

Suite Dir: /root/Agent/Code/DxEvolve/clinical_xskill_runs/clinical_xskill_two_exp_only

## Overall Metrics

| Experiment   |   Num Cases |   Strict Diagnosis Accuracy |   Gracious Diagnosis Accuracy |   PE Agreement |   Laboratory-set F1 |   Imaging-set F1 |   Action-order Concordance |   Rounds |   Invalid Tools |   Unnecessary Laboratory Tests |   Unnecessary Imaging |   Action Parsing |   Diagnosis Parsing |   Treatment Parsing |   PE Timing Score |   Lab Adherence Score |   Imaging Adherence Score |   Guideline Adherence Score |
|:-------------|------------:|----------------------------:|------------------------------:|---------------:|--------------------:|-----------------:|---------------------------:|---------:|----------------:|-------------------------------:|----------------------:|-----------------:|--------------------:|--------------------:|------------------:|----------------------:|--------------------------:|----------------------------:|
| dxevolve     |         400 |                      0.8725 |                        0.8725 |         0.9675 |            0.165806 |         0.637322 |                   0.928333 |     5.06 |           0.345 |                          3.295 |                  0.41 |                1 |              0.0775 |              0.0075 |                96 |               82.6667 |                      72.5 |                     83.7222 |

## Metrics by Pathology

| Experiment   | Pathology      |   Num Cases |   Strict Diagnosis Accuracy |   Gracious Diagnosis Accuracy |   PE Agreement |   Laboratory-set F1 |   Imaging-set F1 |   Action-order Concordance |   Rounds |   Invalid Tools |   Unnecessary Laboratory Tests |   Unnecessary Imaging |   Action Parsing |   Diagnosis Parsing |   Treatment Parsing |   PE Timing Score |   Lab Adherence Score |   Imaging Adherence Score |   Guideline Adherence Score |
|:-------------|:---------------|------------:|----------------------------:|------------------------------:|---------------:|--------------------:|-----------------:|---------------------------:|---------:|----------------:|-------------------------------:|----------------------:|-----------------:|--------------------:|--------------------:|------------------:|----------------------:|--------------------------:|----------------------------:|
| dxevolve     | appendicitis   |         174 |                    0.971264 |                      0.971264 |       0.994253 |            0.143284 |         0.750766 |                   0.954023 |  4.6954  |        0.178161 |                        1.12644 |             0.0632184 |                1 |           0.0574713 |           0         |           98.8506 |               91.3793 |                   76.4368 |                     88.8889 |
| dxevolve     | pancreatitis   |          82 |                    0.731707 |                      0.731707 |       0.902439 |            0.165821 |         0.483839 |                   0.894309 |  5.47561 |        0.365854 |                        3       |             0.670732  |                1 |           0.109756  |           0         |           89.0244 |               64.6341 |                   59.1463 |                     70.935  |
| dxevolve     | cholecystitis  |         108 |                    0.842593 |                      0.842593 |       0.972222 |            0.203331 |         0.571311 |                   0.91358  |  5.39815 |        0.5      |                        7.07407 |             0.87037   |                1 |           0.0555556 |           0.0277778 |           96.2963 |               83.9506 |                   72.6852 |                     84.3107 |
| dxevolve     | diverticulitis |          36 |                    0.805556 |                      0.805556 |       0.972222 |            0.162059 |         0.63664  |                   0.925926 |  4.86111 |        0.638889 |                        3.11111 |             0.111111  |                1 |           0.166667  |           0         |           97.2222 |               77.7778 |                   83.3333 |                     86.1111 |

## Metric Notes

- Strict Diagnosis Accuracy: exact final diagnosis accuracy.
- Gracious Diagnosis Accuracy: clinically reasonable diagnosis accuracy with evaluator tolerance.
- Guideline Adherence Score: average of PE timing, lab adherence, and imaging adherence.
- PE Agreement: whether the agent performed physical examination in the case.
- Laboratory-set F1: overlap between requested lab set and chart-derived lab set.
- Imaging-set F1: overlap between requested imaging set and chart-derived imaging set.
- Action-order Concordance: agreement with the broad clinician order PE -> labs -> imaging.
- Experience Adoption Rate: how often retrieved experience recommendations are followed in the next two actions.
- Skill Workflow Alignment: agreement between adapted skill workflow suggestions and later executed actions.
- Improvement Case Rate vs DxEvolve: fraction of evaluation cases corrected relative to the DxEvolve baseline.
