# Build the final dataset used by the model:
#   average temperature, power, temperature range (max - min) + label
# Usage: python make_dataset.py
from pathlib import Path
import logging

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'final_dataset'
SOURCES = [('training.csv', 'final_training.csv'),
           ('testing.csv', 'final_testing.csv')]
HEADER = ['date', 'avg (temperature)', 'power', 'temperature range', 'label']

logger = logging.getLogger('make_dataset')


def convert(src, dst):
    # Step 1. Read the raw file (same ", " separator as the original data)
    with open(src, 'r') as f:
        columns = f.readline().strip().split(', ')
        rows = [line.strip().split(', ') for line in f if line.strip()]
    idx = {name: i for i, name in enumerate(columns)}

    # Step 2. Keep average temperature and power, add temperature range
    out = []
    for r in rows:
        avg_t = float(r[idx['avg (temperature)']])
        t_range = float(r[idx['max (temperature)']]) - float(r[idx['min (temperature)']])
        power = float(r[idx['power']])
        out.append([r[idx['date']], f'{avg_t:g}', f'{power:g}',
                    f'{round(t_range, 2):g}', r[idx['label']]])

    # Step 3. Save
    with open(dst, 'w') as f:
        f.write(', '.join(HEADER) + '\n')
        for r in out:
            f.write(', '.join(r) + '\n')

    labels = [int(r[-1]) for r in out]
    logger.info('%s -> %s: %d rows (normal %d, abnormal %d), columns %s',
                src.name, dst.relative_to(ROOT), len(out),
                labels.count(0), labels.count(1), HEADER)


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    OUTPUT.mkdir(exist_ok=True)
    for src, dst in SOURCES:
        convert(ROOT / src, OUTPUT / dst)


if __name__ == '__main__':
    main()
