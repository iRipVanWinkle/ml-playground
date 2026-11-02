import { describe, expect, it } from 'vitest';
import { buildExplainerInput } from './build-input';
import { SCENARIOS } from './test-fixtures';
import type { ExplainOptions } from './types';
import { validate } from './validate';

const input = buildExplainerInput(SCENARIOS.linearGood());
const full: ExplainOptions = { audience: 'beginner', focus: 'full' };

const VALID = `## Dataset
The Fixture data dataset has 400 training rows and 100 test rows with 2 input features.

## Model
The model is Linear Regression trained with Batch Gradient Descent at a Learning Rate of 0.01.

## Training results
Training ran all 100 iterations. On the test set R² is 0.832, close to the 0.851 on the training set.

## What to try next
- Add a Polynomial transformation in Transformations to fit curved patterns.
- Try another Model Type on this Dataset and compare the scores.`;

const rules = (text: string, options = full) =>
    validate(text, input, options).errors.map((e) => e.rule);

describe('validate', () => {
    it('accepts a correct explanation', () => {
        const result = validate(VALID, input, full);
        expect(result.errors).toEqual([]);
        expect(result.ok).toBe(true);
        expect(result.stats.sections.map((s) => s.heading)).toHaveLength(4);
    });

    it('requires the headings of the focus, in order', () => {
        expect(rules(VALID, { audience: 'beginner', focus: 'metrics' })).toContain('headings');
        const swapped = VALID.replace('## Dataset', '## Model').replace(
            '## Model\nThe model',
            '## Dataset\nThe model',
        );
        expect(rules(swapped)).toContain('headings');
        expect(rules(`Here is the explanation.\n${VALID}`)).toContain('headings');
        expect(rules(VALID.replace('## Model', '## The model'))).toContain('headings');
    });

    it('accepts a focused explanation with its two headings', () => {
        const metricsOnly = VALID.slice(VALID.indexOf('## Training results'));
        expect(rules(metricsOnly, { audience: 'beginner', focus: 'metrics' })).toEqual([]);
    });

    it('rejects numbers that are not in the input', () => {
        expect(rules(VALID.replace('0.832', '0.77'))).toContain('numbers');
        expect(rules(VALID.replace('400 training rows', '500 training rows'))).toContain('numbers');
    });

    it('enforces length limits', () => {
        const long = VALID.replace(
            'Training ran all 100 iterations.',
            'Training ran all 100 iterations. ' + 'The loss kept going down nicely. '.repeat(20),
        );
        expect(rules(long)).toContain('length');
        expect(rules(VALID.replace(/## Model\n.*\n/, '## Model\nLinear model.\n'))).toContain(
            'length',
        );
    });

    it('requires 1-3 bullets that name real controls', () => {
        expect(rules(VALID.replace('- Try another', 'Try another'))).toContain('recommendations');
        expect(rules(VALID + '\n- Lower the Learning Rate.\n- Raise Max Iterations.')).toContain(
            'recommendations',
        );
        expect(rules(VALID.replace('in Transformations', 'with care'))).toEqual([]); // second bullet still names one
        expect(
            rules(
                VALID.replace('- Try another Model Type on this Dataset', '- Try something else'),
            ),
        ).toContain('recommendations');
    });

    it('rejects controls the model lacks and concepts the playground lacks', () => {
        expect(
            rules(VALID.replace('Try another Model Type', 'Lower Max Depth on this Model Type')),
        ).toContain('recommendations');
        expect(
            rules(VALID.replace('Try another Model Type', 'Add dropout and another Model Type')),
        ).toContain('recommendations');
    });

    it('rejects non-English text and unsupported Markdown', () => {
        expect(rules(VALID.replace('Training ran', 'Навчання тривало'))).toContain('english');
        expect(rules(VALID.replace('- Try', '1. Try'))).toContain('format');
        expect(rules(VALID.replace('- Try', '* Try'))).toContain('format');
        expect(rules(VALID + '\n```\ncode\n```')).toContain('format');
    });
});
