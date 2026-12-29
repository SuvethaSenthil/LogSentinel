\# LogSentinel: Log Anomaly Detection (Version 1)



Classifies HDFS block log sequences as Normal or Anomalous using a

BiLSTM with attention, built in PyTorch.



\## Pipeline

HDFS logs -> Drain3 templates -> event ID sequences -> BiLSTM + Attention



\- Split by block ID: 70% train, 15% validation, 15% test (stratified, seed 42)

\- Templates learned from training blocks only (44 templates)

\- Sequences use the first 50 events

\- Cut-off score (0.99) chosen on validation data



\## Results (test set)

| Test blocks | Count | Anomalies | Precision | Recall | F1 |

|---|---|---|---|---|---|

| All | 86,259 | 2,525 | 99.76% | 99.56% | 99.66% |

| Sequences not seen in training | 1,904 | 510 | 99.01% | 97.84% | 98.42% |



Accuracy on all test blocks is 99.98%, but only about 2.9% of blocks are

anomalies, so precision, recall and F1 are more informative.



!\[Confusion matrix](confusion\_matrix.png)

!\[Loss curve](loss\_curve.png)



\## Limitations

\- 97.8% of test blocks have a sequence (first 50 events) identical to one

&#x20; in training, because HDFS logs are highly repetitive.

\- Events after the 50th are ignored.

\- Attention weights show where the model looked, not the cause of a failure.

\- Tested on HDFS only.



\## Run it (Windows, Python 3.14)

&#x20;   py -3.14 -m venv .venv

&#x20;   .venv\\Scripts\\activate

&#x20;   pip install -r requirements.txt



Download HDFS\_v1.zip from \[LogHub](https://github.com/logpai/loghub) and

extract it into `data/raw`. Then:



&#x20;   python step1\_split.py

&#x20;   python step3\_learn\_v3.py

&#x20;   python step4\_sequences.py

&#x20;   python train.py

&#x20;   python evaluate.py

&#x20;   python predict.py --block <BLOCK\_ID>


## Version 2: Live monitoring
A Streamlit dashboard replays log lines as if they were arriving live.

1. Early alert: after 10 minutes of silence (log time), a model trained
   on partial sequences checks the block.
2. Final check: the Version 1 model checks the finished history.

| Early stage, validation set | Precision | Recall | F1 |
|---|---|---|---|
| Version 1 model | 99.67% | 47.43% | 64.27% |
| Live model | 96.81% | 55.27% | 70.36% |

47.1% of validation anomalies look identical to a normal training block
after 10 minutes, which limits early detection.

Demo replay (1,000 test blocks, 27 anomalies): early alerts caught 13
with 1 false alarm; the final check caught 26 with none.

![Dashboard](dashboard.png)

Run it, after the Version 1 steps:

    python make_snapshot.py
    python train_live.py
    python make_demo.py
    streamlit run app.py

## Version 3: Investigating failures
The model detects anomalies; simple rules suggest what to check.

- Clue groups: data transfer error, delete problem, record mismatch,
  block copied again, empty data packet, write never completed.
- Validation blocks with at least one clue: 100.0% of anomalies and
  0.4% of normal blocks.
- report.py creates a timeline report for one block.
- The dashboard shows possible problems for each flagged block.

### Computers linked to more failures
| Computer | Training | Validation |
|---|---|---|
| 10.251.39.160 | 17.63% | 16.98% |
| 10.251.106.10 | 15.25% | 17.74% |
| 10.251.123.33 | 11.10% | 10.57% |
| 10.251.107.50 | 8.73% | 8.26% |

Average failure rate: 2.93%.

Limitations: the dataset has no root cause labels, so clues and suspect
computers are not proven causes.

    python causes.py
    python report.py
    python hosts.py

