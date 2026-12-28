"""
Kafka producer: replays the held-out rows as a live sensor stream.

Every row becomes one JSON message on the topic. Rows are spread over a few
simulated machines (M1..M5) and stamped with the current time, so the dashboard
looks like a factory floor monitor.
"""
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone

import pandas as pd
from confluent_kafka import Producer

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka:9092")
TOPIC = os.getenv("KAFKA_TOPIC", "machine-sensors")
CSV_PATH = os.getenv("STREAM_CSV", "/app/data/stream_part.csv")
RATE = float(os.getenv("EVENTS_PER_SECOND", "2"))     # messages per second
N_MACHINES = int(os.getenv("N_MACHINES", "5"))
LOOP = os.getenv("LOOP", "true").lower() == "true"     # start again at the end of the file

FIELDS = ["udi", "product_id", "type", "air_temp_k", "process_temp_k", "rpm",
          "torque_nm", "tool_wear_min", "label", "failure_type"]

running = True


def stop(*_):
    global running
    running = False


def wait_for_file(path, timeout=600):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > timeout:
            sys.exit(f"{path} not found - did the trainer run?")
        print(f"waiting for {path} ...", flush=True)
        time.sleep(5)


def delivery_report(err, msg):
    if err is not None:
        print(f"delivery failed: {err}", flush=True)


def main():
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    wait_for_file(CSV_PATH)
    df = pd.read_csv(CSV_PATH, keep_default_na=False)[FIELDS]
    print(f"loaded {len(df)} rows, sending {RATE}/s to '{TOPIC}' on {BOOTSTRAP}", flush=True)

    producer = Producer({"bootstrap.servers": BOOTSTRAP, "linger.ms": 5,
                         "client.id": "sensor-producer"})
    sent, pause = 0, 1.0 / RATE
    while running:
        for i, row in enumerate(df.itertuples(index=False)):
            if not running:
                break
            record = row._asdict()
            machine = f"M{(i % N_MACHINES) + 1}"
            record.update({
                "event_time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "machine_id": machine,
                "udi": int(record["udi"]),
                "label": int(record["label"]),
            })
            for k in ("air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min"):
                record[k] = float(record[k])
            # key = machine id -> all messages of one machine go to the same partition (keeps order)
            producer.produce(TOPIC, key=machine, value=json.dumps(record),
                             callback=delivery_report)
            producer.poll(0)
            sent += 1
            if sent % 50 == 0:
                print(f"sent {sent} messages", flush=True)
            time.sleep(pause)
        if not LOOP:
            break
    producer.flush(10)
    print(f"stopped after {sent} messages", flush=True)


if __name__ == "__main__":
    main()
