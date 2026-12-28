# Real-Time Predictive Maintenance with Kafka, Spark and MLlib
 
Data Analytics · Semester Project
Yüksel Mert Kırdar
 
An end-to-end streaming system that predicts **machine failures** from sensor readings in real time,
built with Apache Kafka, Spark Structured Streaming, Spark MLlib and a Streamlit dashboard.
 
```
ai4i2020.csv ──► trainer (Spark MLlib) ──► model + stream_part.csv
                                                  │
                     producer (Python) ◄──────────┘
                          │  JSON, 2 messages per second, 5 simulated machines (M1–M5)
                          ▼
              Kafka topic "machine-sensors" (3 partitions, KRaft)
                          │
                          ▼
     Spark Structured Streaming ─► same pre-processing + Random Forest ─► output/predictions (Parquet)
                                                                                  │
                                                  Streamlit dashboard ◄───────────┘  (refreshes every 5 s)
```
 
## Project structure
 
| Folder / file | Contents |
|---|---|
| `data/` | The dataset (`ai4i2020.csv`). `stream_part.csv` is created here after training. |
| `spark/common.py` | Shared settings, column names, Kafka message schema |
| `spark/train.py` | Offline training: 70/30 split, comparison of 3 models, saves the best one |
| `spark/stream.py` | Reads from Kafka → predicts → writes Parquet |
| `producer/producer.py` | Replays the held-out data to Kafka as a live stream |
| `dashboard/dashboard.py` | Streamlit live dashboard |
| `docker-compose.yml` | All services |
| `models/`, `output/` | Created automatically at run time (model, predictions, `metrics.json`) |
 
## 1. Dataset
 
**AI4I 2020 Predictive Maintenance Dataset**
UCI: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
 
Licensed under CC BY 4.0. The file is already included as `data/ai4i2020.csv`. If it is missing, download it from the link
above and place it in the `data/` folder with exactly this name.
 
## 2. Running the system (Docker Desktop)
 
Requirement: Docker Desktop running, with at least **4 GB RAM** assigned (Settings → Resources).
 
Open a terminal in the project folder:
 
```powershell
docker compose up --build
```
 
The first start takes a few minutes (images are downloaded and the model is trained). In order:
 
1. `kafka` starts, `kafka-init` creates the topic.
2. `trainer` trains the models, prints the results and exits. This is expected.
3. `producer` starts sending messages and `spark-stream` starts predicting.
 
| Address | What |
|---|---|
| http://localhost:8501 | **Live dashboard** |
| http://localhost:4040 | Spark UI (Structured Streaming tab: input rate, processing time) |
 
To stop: `Ctrl+C`, then `docker compose down`. Later starts do not need `--build`.
 
### Useful commands
 
```powershell
# Follow the logs of one service
docker compose logs -f spark-stream
 
# Retrain the models and print their metrics (other services keep running)
docker compose run --rm -e RETRAIN=true trainer
 
# Show the first 5 messages in Kafka
docker compose exec kafka /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server localhost:9092 --topic machine-sensors --from-beginning --max-messages 5
 
# Topic details (partitions, leader)
docker compose exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --describe --topic machine-sensors
```
 
### Starting from scratch
 
To clear the dashboard and reset the Kafka offsets:
 
```powershell
docker compose down
Remove-Item -Recurse -Force output\predictions, output\checkpoints
docker compose up
```
 
To also discard the model, delete the `models` folder and `data/stream_part.csv`.
 
## 3. Settings
 
Can be changed in `docker-compose.yml`:
 
| Variable | Service | Default | Meaning |
|---|---|---|---|
| `EVENTS_PER_SECOND` | producer | 2 | Messages sent per second |
| `N_MACHINES` | producer | 5 | Number of simulated machines |
| `LOOP` | producer | true | Start again when the file ends |
| `TRIGGER_INTERVAL` | spark-stream | 3 seconds | Micro-batch interval |
| `SPARK_DRIVER_MEMORY` | trainer, spark-stream | 2g | Use 1g on machines with little RAM |
 
## 4. Method summary
 
- **Data:** 10,000 records, 14 columns. Target `Machine failure` (0/1), failure rate 3.39%.
- **Leakage:** the failure-mode columns `TWF, HDF, PWF, OSF, RNF` reveal the target directly, so they are
  removed from the features and used only to show the failure type on the dashboard.
- **Split:** stratified 70% training / 30% held out. The held-out part is used for evaluation and is
  also streamed by the producer, so the live model only sees records it was not trained on.
- **MLlib pipeline (identical for training and streaming):**
  1. `SQLTransformer`: derived features — temperature difference, mechanical power, wear × torque
  2. `StringIndexer` + `OneHotEncoder`: product type (L/M/H)
  3. `VectorAssembler` + `StandardScaler`
  4. Classifier: Logistic Regression, Random Forest and GBT are compared; the highest F1 is kept.
- **Imbalance:** balanced class weights (`weightCol`); evaluated with F1, recall, precision, ROC-AUC
  and PR-AUC instead of accuracy.
- **Result:** Random Forest, F1 0.818, ROC-AUC 0.982 (81 of 106 failures caught, 11 false alarms).
- **Outputs:** `output/metrics.json` holds all metrics, confusion matrices and feature importances.
 
Versions: Kafka 4.0.0 (KRaft), Spark / PySpark 3.5.3, Python 3.11, Java 17, Streamlit 1.66.
 
## Troubleshooting
 
- **`Dataset not found`**: `data/ai4i2020.csv` is missing or has a different name.
- **`spark-stream` waits at first start**: it downloads the Kafka connector from Maven once; later starts use the cache.
- **Dashboard shows "Waiting for the first predictions"**: check `docker compose logs spark-stream` for batches.
- **Out of memory / very slow**: give Docker Desktop more RAM or set `SPARK_DRIVER_MEMORY: 1g`.
- **Port in use (8501 / 4040 / 9094)**: close the other program or change the left-hand port in `docker-compose.yml`.
 