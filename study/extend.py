"""Use the same prompt and generation options for the remaining IDs."""
import argparse
import whole

first = set(whole.sample())
whole.sample = lambda: (f"s{i:04d}" for i in range(1000) if f"s{i:04d}" not in first)
parser=argparse.ArgumentParser()
parser.add_argument("port")
parser.add_argument("output")
parser.add_argument("--workers",type=int,default=4)
whole.run(parser.parse_args(namespace=argparse.Namespace(smoke=False)))
