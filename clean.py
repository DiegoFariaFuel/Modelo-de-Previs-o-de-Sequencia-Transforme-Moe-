#!/usr/bin/env python3
"""Limpeza segura do projeto.
Uso:
  python clean.py # dry-run (padrão): mostra o que seria removido
  python clean.py --no-dry-run --yes   # executa a remoção sem pedir confirmação
  python clean.py -p '*.tmp' --no-dry-run --yes  # adiciona patterns
  python clean.py --include-backups --no-dry-run --yes  # inclui backups/

Este script NÃO remove diretórios importantes por padrão (ex.: `backups/`, `modelo/`) a menos que
as opções específicas sejam passadas.
"""

from __future__ import annotations
import argparse
import glob
import os
import shutil
import sys
from typing import List

DEFAULT_PATTERNS: List[str] = [
    'logs', 'logs/*',
    '*.pt', '*_ts.pt', '*best*.pt',
    '*.onnx',
    '*_evaluation_report.json',
    'sweep_*.json', 'sweep_report.json', 'sweep_report_partial.json',
    'resume_summary.json',
    '*.log', '*.pid',
    'logs/resume_chunks',
    '*.txt'
]


def find_matches(patterns: List[str]):
    matches = set()
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            # ignore current dir references
            if p in ('.', './'):
                continue
            matches.add(p)
    return sorted(matches)


def remove_path(p: str, verbose: bool = False) -> bool:
    try:
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p)
        else:
            os.remove(p)
        if verbose:
            print(f"Removed: {p}")
        return True
    except Exception as e:
        print(f"Failed to remove {p}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Limpeza segura do projeto')
    parser.add_argument('--yes', action='store_true', help='Executa as deleções sem pedir confirmação')
    parser.add_argument('--no-dry-run', dest='dry_run', action='store_false', help='Executa as deleções (equivalente a --yes)')
    parser.add_argument('--pattern', '-p', action='append', default=[], help='Padrão glob adicional a remover (pode repetir)')
    parser.add_argument('--include-backups', action='store_true', help='Incluir o diretório backups/ nas remoções')
    parser.add_argument('--include-modelo', action='store_true', help='Incluir o diretório modelo/ nas remoções')
    parser.add_argument('--verbose', '-v', action='store_true', help='Mais verboso')
    args = parser.parse_args()

    patterns = list(DEFAULT_PATTERNS)
    patterns.extend(args.pattern)
    if args.include_backups:
        patterns.extend(['backups', 'backups/*'])
    if args.include_modelo:
        patterns.extend(['modelo', 'modelo/*'])

    matches = find_matches(patterns)

    if not matches:
        print('Nada encontrado para remover com os padrões atuais.')
        return 0

    print('Itens encontrados (%d):' % len(matches))
    for m in matches:
        print('  ' + m)

    if args.dry_run:
        print('\nDry-run: nenhuma ação foi tomada. Use --no-dry-run --yes para executar a remoção.')
        return 0

    # not a dry run
    if not args.yes:
        ans = input('\nRealmente remover os itens acima? [y/N]: ').strip().lower()
        if ans != 'y':
            print('Abortado pelo usuário.')
            return 1

    removed = 0
    failed = 0
    for p in matches:
        ok = remove_path(p, verbose=args.verbose)
        if ok:
            removed += 1
        else:
            failed += 1

    print(f"\nRemovidos: {removed}, falhas: {failed}")
    return 0 if failed == 0 else 2


if __name__ == '__main__':
    sys.exit(main())
