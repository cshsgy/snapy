#!/usr/bin/env python3
"""Embed the state-derived reference column (JSON from stage1_x1 STAGE1_DUMP_COLUMN) into decks b..h."""
import json, sys, pathlib
S = pathlib.Path('/home/sam/.local/share/slack-agents/ziwei/workspace/aam/soundwave/stage1')
col = json.load(open(sys.argv[1] if len(sys.argv) > 1 else S / 'column.json'))
def fmt(v): return ', '.join(f'{x:.10g}' for x in v)
block = ['    reference-column:', f"      pressure: {col['pressure']:.10g}",
         f"      height: [{fmt(col['height'])}]", f"      temperature: [{fmt(col['temperature'])}]",
         '      mass-fractions:']
for name, ys in col['mass_fractions'].items():
    block.append(f"        {name}: [{fmt(ys)}]")
block = '\n'.join(block) + '\n'
for arm in 'bcdegh':
    p = S / 'decks' / f'x1_{arm}.yaml'; s = p.read_text()
    assert 'reference-column' not in s, p
    s = s.replace('    perturbation: true\n', '    perturbation: true\n' + block, 1)
    p.write_text(s); print(arm, 'embedded', len(col['height']), 'levels')
