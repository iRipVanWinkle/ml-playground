import { describe, expect, it } from 'vitest';
import { buildExplainerInput } from './build-input';
import { renderTemplate } from './template';
import { SCENARIOS } from './test-fixtures';
import type { Audience, Focus } from './types';
import { validate } from './validate';

const AUDIENCES: Audience[] = ['beginner', 'intermediate'];
const FOCUSES: Focus[] = ['full', 'dataset', 'model', 'metrics'];

const cases = Object.keys(SCENARIOS).flatMap((scenario) =>
    AUDIENCES.flatMap((audience) => FOCUSES.map((focus) => [scenario, audience, focus] as const)),
);

describe('renderTemplate', () => {
    it.each(cases)('%s / %s / %s passes the validator', (scenario, audience, focus) => {
        const input = buildExplainerInput(SCENARIOS[scenario as keyof typeof SCENARIOS]());
        const text = renderTemplate(input, { audience, focus });
        const result = validate(text, input, { audience, focus });
        expect(result.errors, text).toEqual([]);
    });

    it('explains the most important problems first', () => {
        const input = buildExplainerInput(SCENARIOS.linearDiverged());
        const text = renderTemplate(input, { audience: 'beginner', focus: 'full' });
        expect(text).toContain('Training diverged');
        expect(text).toMatch(
            /- Lower the Learning Rate to 0\.5 and set Normalization to Z-Score\./,
        );
    });

    it('recommends concrete values that come from the findings', () => {
        const knn = renderTemplate(buildExplainerInput(SCENARIOS.knnK1Unscaled()), {
            audience: 'intermediate',
            focus: 'full',
        });
        expect(knn).toContain('Raise Neighbors (K) to 5');

        const linear = renderTemplate(
            buildExplainerInput(SCENARIOS.linearStillImprovingUnscaled()),
            {
                audience: 'intermediate',
                focus: 'metrics',
            },
        );
        expect(linear).toContain('Raise Max Iterations to 300');
    });

    it('is deterministic', () => {
        const input = buildExplainerInput(SCENARIOS.logisticOvrImbalanced());
        const options = { audience: 'beginner', focus: 'full' } as const;
        expect(renderTemplate(input, options)).toBe(renderTemplate(input, options));
    });
});
