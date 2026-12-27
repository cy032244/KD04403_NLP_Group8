#!/usr/bin/env python3
"""Harvey's M1 pipeline: inspect, clean, split by post, and produce EDA."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

RAW_REL = Path('01_Original_Dataset/annotated_bicodemix_publicsa_v2.csv')
EXPECTED_MD5 = '0a388753e8f8a08928f29d45ed46a129'
SENTIMENTS = {'positive', 'neutral', 'negative'}
SARCASM = {'sarc', 'notsarc'}
LANGUAGES = {'my', 'en', 'cm'}
COLUMNS = ['text', 'label', 'lang_id', 'sarcasm', 'post_id']
RATIOS = {'train': 0.70, 'val': 0.10, 'test': 0.20}
URL_RE = re.compile(
    r'(?i)\b(?:https?://|www\.)\S+'
    r'|(?<![\w-])#?(?:[\w-]+\.)+(?:gov\.my|com\.my|net\.my|org\.my|edu\.my)\b\S*'
    r'|(?<![\w-])[\w-]+\.com@[a-z][\w.]*'
)
MENTION_RE = re.compile(r'(?<!\w)@[\w.]+', re.UNICODE)
INLINE_MENTION_RE = re.compile(r'(?P<prefix>[A-Za-z][A-Za-z0-9_]*)@(?P<handle>[A-Za-z][A-Za-z0-9_.]*)')
AT_ARTIFACT_RE = re.compile(r'@+')
ARTIFACT_RE = re.compile(r'\?{2,}')
MISSING = {'', '---', '----', 'na', 'n/a', 'null', 'none'}


def read_source(root: Path):
    path = root / RAW_REL
    if not path.is_file():
        raise FileNotFoundError(f'Original dataset not found: {path}')
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        headers = reader.fieldnames or []
    return path, digest, headers, rows


def normalize_space(value: str) -> str:
    return re.sub(r'\s+', ' ', (value or '').strip())


def clean_comment(value: str):
    """Remove brief-specified URLs, @mentions and repeated-question-mark artifacts."""
    value = value or ''
    counts = {
        'url_tokens': len(URL_RE.findall(value)),
        'mention_tokens': 0,
        'question_mark_artifact_runs': len(ARTIFACT_RE.findall(value)),
    }
    value = URL_RE.sub(' ', value)
    counts['mention_tokens'] += len(MENTION_RE.findall(value))
    value = MENTION_RE.sub(' ', value)
    def clean_inline_mention(match):
        prefix, handle = match.group('prefix', 'handle')
        counts['mention_tokens'] += 1
        # Joined lowercase words are usually spacing noise (for example, "Seem@like").
        # A capitalized handle or an all-caps prefix marks a joined username mention.
        if prefix.isupper() or handle[0].isupper():
            return prefix
        return f'{prefix} {handle}'
    value = INLINE_MENTION_RE.sub(clean_inline_mention, value)
    counts['mention_tokens'] += len(AT_ARTIFACT_RE.findall(value))
    value = AT_ARTIFACT_RE.sub(' ', value)
    value = ARTIFACT_RE.sub(' ', value)
    return normalize_space(value), counts


def post_id_for(value: str) -> str:
    """Make a stable opaque group id from the source post/keyword value."""
    return 'POST_' + hashlib.sha256(value.encode('utf-8')).hexdigest()[:12].upper()


def write_csv(path: Path, rows, fields=COLUMNS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def inspect(root: Path):
    src, digest, headers, raw_rows = read_source(root)
    label_counts = Counter((r.get('majority_sent') or '').strip().casefold() or '(missing)' for r in raw_rows)
    post_values = {(r.get('post/keyword') or '') for r in raw_rows}
    removal_counts = Counter()
    for row in raw_rows:
        _, counts = clean_comment(row.get('comment/tweet', ''))
        removal_counts.update(counts)
    report = {
        'source_file': str(src.relative_to(root)), 'source_bytes': src.stat().st_size,
        'source_md5': digest, 'zenodo_expected_md5': EXPECTED_MD5,
        'source_checksum_matches_zenodo': digest == EXPECTED_MD5,
        'source_rows': len(raw_rows), 'source_columns': headers,
        'source_posts_or_keywords': len(post_values),
        'missing_majority_sentiment_rows': sum(1 for r in raw_rows if (r.get('majority_sent') or '').strip().casefold() not in SENTIMENTS),
        'sentiment_counts': dict(label_counts),
        'text_cleanup_candidates': dict(removal_counts),
        'notes': [
            'The source CSV is read-only and remains unchanged.',
            'The source has post/keyword rather than a separate post_id column; derived opaque post IDs group those source values.',
            'No source rows or usernames are copied to this evidence report.',
        ],
    }
    out = root / '06_Evidence' / 'dataset_inspection.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def clean(root: Path):
    _, _, _, raw_rows = read_source(root)
    records = []
    removal_counts = Counter()
    dropped_no_majority = 0
    dropped_empty_text = 0
    for source_index, row in enumerate(raw_rows):
        label = (row.get('majority_sent') or '').strip().casefold()
        if label not in SENTIMENTS:
            dropped_no_majority += 1
            continue
        text, changes = clean_comment(row.get('comment/tweet', ''))
        removal_counts.update(changes)
        if not text:
            dropped_empty_text += 1
            continue
        post_source = row.get('post/keyword') or ''
        post_id = post_id_for(post_source)
        sarcasm = (row.get('majority_sarc') or '').strip().casefold()
        language = (row.get('lang_id') or '').strip().casefold()
        records.append({
            'text': text,
            'label': label,
            'lang_id': language if language in LANGUAGES else '',
            'sarcasm': sarcasm if sarcasm in SARCASM else '',
            'post_id': post_id,
            '_source_index': source_index,
        })
    # Remove repeated cleaned comments across the dataset, including across
    # posts. If duplicate rows disagree on sentiment or sarcasm, drop the full
    # group rather than choosing an unsupported label.
    groups = defaultdict(list)
    for row in records:
        groups[row['text'].casefold()].append(row)
    deduped = []
    duplicate_rows_removed = 0
    duplicate_groups_with_label_conflicts = 0
    rows_removed_conflicting_duplicate_groups = 0
    for group in groups.values():
        labels = {(row['label'], row['sarcasm']) for row in group}
        if len(labels) > 1:
            duplicate_groups_with_label_conflicts += 1
            rows_removed_conflicting_duplicate_groups += len(group)
            continue
        duplicate_rows_removed += len(group) - 1
        deduped.append(group[0])
    for row in deduped:
        row.pop('_source_index', None)
    # Stable column order and no extra identifiers/features in handoff CSVs.
    deduped = [{column: row.get(column, '') for column in COLUMNS} for row in deduped]
    write_csv(root/'02_Data_Cleaning'/'cleaned_dataset.csv', deduped)
    # Retain the previous filename as a clean alias for compatibility.
    write_csv(root/'02_Data_Cleaning'/'model_ready_dataset.csv', deduped)
    report = {
        'source_rows': len(raw_rows),
        'rows_removed_no_majority_sentiment': dropped_no_majority,
        'rows_removed_empty_after_text_cleaning': dropped_empty_text,
        'duplicate_rows_removed': duplicate_rows_removed,
        'duplicate_groups_with_label_conflicts': duplicate_groups_with_label_conflicts,
        'rows_removed_for_conflicting_duplicate_labels': rows_removed_conflicting_duplicate_groups,
        'cleaned_rows': len(deduped),
        'post_groups': len({r['post_id'] for r in deduped}),
        'text_cleanup_counts': dict(removal_counts),
        'output_columns': COLUMNS,
        'deduplication_rule': 'Deduplicate globally by casefolded cleaned text, including across posts. For label-consistent duplicate groups, keep the first source occurrence. Drop the whole group when duplicates disagree on sentiment or sarcasm.',
        'post_id_rule': 'SHA-256 prefix of the exact source post/keyword value; raw post/keyword content is not exported.',
        'cleaning_rules': [
            'Drop rows without a recognized majority sentiment.',
            'Remove URLs, @mentions and consecutive question-mark artifacts (two or more question marks).',
            'Collapse whitespace; preserve case, hashtags, single question marks, emoji, and Malay/code-mixed wording.',
            'Export only text, label, lang_id, sarcasm, and opaque post_id.',
        ],
    }
    (root/'02_Data_Cleaning'/'cleaning_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return deduped, report


def grouped_split(rows, seed=42):
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['post_id']].append(row)
    groups = list(grouped.values())
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    names = ('train', 'val', 'test')
    ratios = [RATIOS[n] for n in names]
    total = len(rows)
    label_totals = Counter(r['label'] for r in rows)
    sizes = [0, 0, 0]
    label_counts = [Counter(), Counter(), Counter()]
    assigned = [[], [], []]

    def global_cost(candidate_index, group):
        group_labels = Counter(r['label'] for r in group)
        score = 0.0
        for i, ratio in enumerate(ratios):
            size = sizes[i] + (len(group) if i == candidate_index else 0)
            score += ((size - ratio*total) / max(1, total)) ** 2
            for label in label_totals:
                count = label_counts[i][label] + (group_labels[label] if i == candidate_index else 0)
                score += ((count - ratio*label_totals[label]) / max(1, label_totals[label])) ** 2
        return score

    for group in groups:
        scores = [global_cost(i, group) for i in range(3)]
        best = min(scores)
        ties = [i for i, score in enumerate(scores) if abs(score-best) < 1e-12]
        chosen = rng.choice(ties)
        assigned[chosen].extend(group)
        sizes[chosen] += len(group)
        label_counts[chosen].update(r['label'] for r in group)
    for chunk in assigned:
        rng.shuffle(chunk)
    return dict(zip(names, assigned))


def split(root: Path, rows=None, seed=42):
    if rows is None:
        rows, _ = clean(root)
    parts = grouped_split(rows, seed)
    split_dir = root/'03_Data_Splitting'
    write_csv(split_dir/'train.csv', parts['train'])
    write_csv(split_dir/'val.csv', parts['val'])
    write_csv(split_dir/'M4_only'/'test.csv', parts['test'])
    post_splits = defaultdict(set)
    for name, chunk in parts.items():
        for row in chunk:
            post_splits[row['post_id']].add(name)
    overlap = sum(len(sets) > 1 for sets in post_splits.values())
    report = {
        'seed': seed,
        'target_ratios_by_rows': RATIOS,
        'grouping_unit': 'post_id derived from exact source post/keyword values',
        'post_groups_total': len(post_splits),
        'post_groups_crossing_splits': overlap,
        'columns': COLUMNS,
        'splits': {
            name: {
                'rows': len(chunk), 'row_ratio': round(len(chunk)/max(1,len(rows)), 6),
                'post_groups': len({r['post_id'] for r in chunk}),
                'sentiment_counts': dict(Counter(r['label'] for r in chunk)),
                'sarcasm_counts': dict(Counter(r['sarcasm'] for r in chunk)),
                'language_counts': dict(Counter(r['lang_id'] for r in chunk)),
                'file': str((split_dir/'M4_only'/'test.csv' if name=='test' else split_dir/f'{name}.csv').relative_to(root)),
            } for name, chunk in parts.items()
        },
        'total_rows': sum(len(chunk) for chunk in parts.values()),
        'test_access_note': 'test.csv is stored under M4_only and is for M4 only; M2 and M3 receive train.csv and val.csv.',
    }
    (split_dir/'split_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if report['total_rows'] != len(rows) or overlap != 0:
        raise ValueError('Split verification failed: row totals or post grouping do not match.')
    return parts, report


def svg_bar_chart(title, labels, values, path: Path, color='#245c8a', x_label='Count'):
    width, height, left, top, bottom = 900, 520, 190, 72, 92
    plot_h = height - top - bottom
    maximum = max(values) if values else 1
    bar_h = min(50, max(26, plot_h // max(1, len(values)) - 8))
    gap = (plot_h - bar_h*len(values)) / max(1, len(values))
    esc = lambda s: str(s).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>', f'<text x="{width/2}" y="38" text-anchor="middle" font-family="Arial" font-size="22" font-weight="bold">{esc(title)}</text>']
    for i, (label, value) in enumerate(zip(labels, values)):
        y = top + i*(bar_h+gap)
        bw = (width-left-60) * (value/maximum if maximum else 0)
        out.append(f'<text x="{left-12}" y="{y+bar_h*0.68}" text-anchor="end" font-family="Arial" font-size="16">{esc(label)}</text>')
        out.append(f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="{bar_h}" fill="{color}"/>')
        out.append(f'<text x="{left+bw+8:.1f}" y="{y+bar_h*0.68}" font-family="Arial" font-size="15">{value:,}</text>')
    out += [f'<text x="450" y="495" text-anchor="middle" font-family="Arial" font-size="13">{esc(x_label)}</text>', '</svg>']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(out), encoding='utf-8')


def eda(root: Path, rows=None, cleaning_report=None):
    if rows is None:
        rows, cleaning_report = clean(root)
    outdir = root/'04_EDA'
    outdir.mkdir(parents=True, exist_ok=True)
    for field in ('label','sarcasm','lang_id'):
        counts = Counter(row[field] or '(missing)' for row in rows)
        ordered = sorted(counts)
        write_csv(outdir/f'{field}_distribution.csv', [
            {'label': key, 'count': counts[key], 'percent': round(100*counts[key]/len(rows),3)} for key in ordered
        ], ['label','count','percent'])
        svg_bar_chart(f'{field} distribution after cleaning', ordered, [counts[k] for k in ordered], outdir/f'{field}_distribution.svg')
    lengths = [len(row['text']) for row in rows]
    edges = [(0,20),(21,40),(41,80),(81,120),(121,200),(201,10**9)]
    bins = []
    for lo, hi in edges:
        label = f'{lo}+' if hi == 10**9 else f'{lo}-{hi}'
        bins.append({'character_range':label,'count':sum(lo<=n<=hi for n in lengths)})
    write_csv(outdir/'text_length_distribution.csv', bins, ['character_range','count'])
    svg_bar_chart('Cleaned comment length distribution', [b['character_range'] for b in bins], [b['count'] for b in bins], outdir/'text_length_distribution.svg', x_label='Comment character range')
    summary = {
        'source_rows': cleaning_report['source_rows'] if cleaning_report else len(rows),
        'cleaned_rows': len(rows),
        'rows_removed_no_majority_sentiment': cleaning_report['rows_removed_no_majority_sentiment'] if cleaning_report else None,
        'duplicate_rows_removed': cleaning_report['duplicate_rows_removed'] if cleaning_report else None,
        'label_counts': {field:dict(Counter(r[field] for r in rows)) for field in ('label','sarcasm','lang_id')},
        'text_length_characters': {'minimum':min(lengths) if lengths else None,'maximum':max(lengths) if lengths else None,'mean':round(statistics.mean(lengths),3) if lengths else None,'median':statistics.median(lengths) if lengths else None},
        'text_length_bins': bins,
    }
    (outdir/'eda_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# Exploratory Data Analysis', '', f"Source rows: **{summary['source_rows']:,}**", f"Cleaned rows: **{len(rows):,}**", '', '## Label counts', '']
    for field in ('label','sarcasm','lang_id'):
        lines.append(f"- **{field}:** " + ', '.join(f'{k} {v:,}' for k,v in sorted(summary['label_counts'][field].items())))
    stats=summary['text_length_characters']
    lines += ['', '## Cleaned comment length', '', f"Characters: min {stats['minimum']}, median {stats['median']}, mean {stats['mean']}, max {stats['maximum']}.", '', '## Files', '']
    lines += [f'- `{field}_distribution.csv` and `{field}_distribution.svg`' for field in ('label','sarcasm','lang_id')]
    lines += ['- `text_length_distribution.csv` and `text_length_distribution.svg`','- `eda_summary.json`']
    (outdir/'eda_summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['inspect','clean','split','eda','all'], nargs='?', default='all')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--seed', type=int, default=42)
    args=parser.parse_args()
    root=args.root.resolve()
    cleaned=None; clean_report=None
    if args.stage in ('inspect','all'):
        print('INSPECTION',json.dumps(inspect(root),ensure_ascii=False,indent=2))
    if args.stage in ('clean','split','eda','all'):
        cleaned,clean_report=clean(root)
        if args.stage in ('clean','all'):
            print('CLEANING',json.dumps(clean_report,ensure_ascii=False,indent=2))
    if args.stage in ('split','all'):
        _,report=split(root,cleaned,seed=args.seed)
        print('SPLITTING',json.dumps(report,ensure_ascii=False,indent=2))
    if args.stage in ('eda','all'):
        print('EDA',json.dumps(eda(root,cleaned,clean_report),ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
