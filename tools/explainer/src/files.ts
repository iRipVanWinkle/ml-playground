import { mkdirSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { REPO_ROOT } from './datasets';

/** Generated data is gitignored (see .gitignore). */
export const DATA_DIR = resolve(REPO_ROOT, 'tools/explainer/data');
mkdirSync(DATA_DIR, { recursive: true });

export function readJsonl<T>(path: string): T[] {
    return readFileSync(path, 'utf8')
        .split('\n')
        .filter((line) => line.trim() !== '')
        .map((line) => JSON.parse(line) as T);
}

export function toJsonl(rows: unknown[]): string {
    return rows.map((row) => JSON.stringify(row)).join('\n') + (rows.length ? '\n' : '');
}
