"""Send scoring traffic to the API for a while (used to exercise the Kubernetes autoscaler)."""
import concurrent.futures as cf
import json
import sys
import time
import urllib.request

url, seconds = sys.argv[1], float(sys.argv[2])
txn = {"type": "TRANSFER", "amount": 50000, "hour": 2, "oldbalance_orig": 51000, "newbalance_orig": 1000,
       "oldbalance_dest": 0, "newbalance_dest": 0, "account_age_days": 20, "txns_last_24h": 3, "new_device": 1}
body = json.dumps([txn] * 500).encode()


def worker(_):
    n, end = 0, time.time() + seconds
    while time.time() < end:
        req = urllib.request.Request(url + "/predict/batch", data=body, headers={"content-type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=30).read()
            n += 1
        except Exception:
            time.sleep(0.5)
    return n


with cf.ThreadPoolExecutor(8) as ex:
    print("batches scored:", sum(ex.map(worker, range(8))))
