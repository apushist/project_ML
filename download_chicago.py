"""Download the columns used by stage 3 from the official Socrata API."""
import csv
import argparse
import io
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

URL = 'https://data.cityofchicago.org/resource/85ca-t3if.csv'
COLUMNS = ['crash_date', 'injuries_total', 'posted_speed_limit', 'num_units',
           'first_crash_type', 'weather_condition', 'lighting_condition',
           'trafficway_type', 'roadway_surface_cond', 'traffic_control_device',
           'alignment', 'road_defect', 'device_condition', 'intersection_related_i',
           'crash_hour', 'crash_month', 'beat_of_occurrence', 'latitude', 'longitude', 'street_name']
parser = argparse.ArgumentParser()
parser.add_argument('--start-year', type=int, default=2018)
parser.add_argument('--end-year', type=int, default=2026)
parser.add_argument('--page-size', type=int, default=5000)
parser.add_argument('--output', default='chicago_crashes_official.csv')
parser.add_argument('--resume', action='store_true')
args = parser.parse_args()
if args.start_year > args.end_year or args.page_size < 1:
    parser.error('Invalid year range or page size')
PAGE_SIZE = args.page_size
destination = Path(args.output)
partial = destination.with_suffix('.partial.csv')
offset = 0
if args.resume and partial.exists():
    with partial.open(newline='', encoding='utf-8') as prior:
        reader = csv.reader(prior)
        if next(reader, []) != [c.upper() for c in COLUMNS]:
            raise ValueError('Partial file has different columns')
        offset = sum(1 for _ in reader)
    print('Resuming at row:', offset, flush=True)
with partial.open('a' if offset else 'w', newline='', encoding='utf-8') as output:
    writer = csv.writer(output)
    if not offset:
        writer.writerow([c.upper() for c in COLUMNS])
    while True:
        params = {'$select': ','.join(COLUMNS),
                  '$where': f"crash_date >= '{args.start_year}-01-01T00:00:00' AND crash_date < '{args.end_year + 1}-01-01T00:00:00'",
                  '$order': 'crash_date,crash_record_id', '$limit': PAGE_SIZE, '$offset': offset}
        request = urllib.request.Request(URL + '?' + urllib.parse.urlencode(params), headers={'User-Agent': 'Mozilla/5.0 stage3-research'})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    rows = list(csv.reader(io.StringIO(response.read().decode('utf-8-sig'))))
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        page = rows[1:]
        writer.writerows(page)
        output.flush()
        offset += len(page)
        print('Downloaded rows:', offset, flush=True)
        if len(page) < PAGE_SIZE:
            break
os.replace(partial, destination)
print('Saved:', destination)
