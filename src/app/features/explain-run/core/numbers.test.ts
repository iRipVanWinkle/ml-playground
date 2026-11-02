import { describe, expect, it } from 'vitest';
import { collectNumbers, extractNumbers, isTraceable, round } from './numbers';

const values = (text: string) => extractNumbers(text).map((t) => t.value);

describe('round', () => {
    it('keeps 3 significant digits and whole numbers above 1000', () => {
        expect(round(0.98242)).toBe(0.982);
        expect(round(52.884)).toBe(52.9);
        expect(round(0.0001)).toBe(0.0001);
        expect(round(16346.7)).toBe(16347);
        expect(round(7)).toBe(7);
    });
});

describe('extractNumbers', () => {
    it('reads decimals, negatives, thousands, percents and multipliers', () => {
        expect(values('R² is -2.41 on 16,346 rows')).toEqual([-2.41, 16346]);
        expect(extractNumbers('accuracy 98.2%')[0]).toMatchObject({ value: 98.2, isPercent: true });
        expect(extractNumbers('about 12 percent')[0]).toMatchObject({ value: 12, isPercent: true });
        expect(values('ranges differ 10x here')).toEqual([10]);
        expect(values('tolerance 1e-4')).toEqual([0.0001]);
    });

    it('ignores digits that are part of names', () => {
        expect(values('L1 (Lasso), L2, x1, param_1, 48x48 pixels, s₀')).toEqual([]);
    });

    it('treats a hyphen between numbers as a separator, not a sign', () => {
        expect(values('layers 16-16')).toEqual([16, 16]);
    });
});

describe('collectNumbers', () => {
    it('walks objects, arrays and numbers inside strings', () => {
        expect(collectNumbers({ a: 1, b: [2, { c: 'degree 3' }], d: 'World report 2017' })).toEqual(
            [1, 2, 3, 2017],
        );
    });
});

describe('isTraceable', () => {
    const pool = [0.982, 52.88, 7.27, 0.605, 0.0549, 20, 1];
    const check = (text: string) => isTraceable(extractNumbers(text)[0], pool);

    it('accepts exact numbers and faithful roundings', () => {
        expect(check('0.982')).toBe(true);
        expect(check('53')).toBe(true);
        expect(check('7.3')).toBe(true);
        expect(check('0.61')).toBe(true);
        expect(check('98.2%')).toBe(true);
        expect(check('98%')).toBe(true);
        expect(check('20%')).toBe(true);
        expect(check('1')).toBe(true);
    });

    it('rejects invented numbers and misleading roundings', () => {
        expect(check('54')).toBe(false);
        expect(check('0.05')).toBe(false); // 9% off from 0.0549
        expect(isTraceable(extractNumbers('100%')[0], [0.998])).toBe(false); // never round up to perfect
        expect(check('0.99')).toBe(false);
        expect(check('42')).toBe(false);
        expect(isTraceable(extractNumbers('0')[0], [0.004])).toBe(false);
    });
});
