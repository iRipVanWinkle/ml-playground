import { expect, test } from '@playwright/test';
import { fileURLToPath } from 'url';
import path from 'path';
import { LinearRegressionPage } from './pages/LinearRegressionPage';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const DATASET_FILE = path.resolve(__dirname, './data/linear_regression_test_data.csv');

class ExplainerPage extends LinearRegressionPage {
    async navigateWithExplainer(): Promise<void> {
        await this.page.goto('/?explainer');
        await expect(this.page).toHaveTitle('Machine Learning Playground');
    }
}

test.describe('Run explainer', () => {
    test('is hidden without the flag', async ({ page }) => {
        const explainer = new ExplainerPage(page, DATASET_FILE);
        await explainer.navigateToPage();
        await explainer.configureDataset();
        await explainer.setBasicConfiguration();
        await explainer.startTraining();
        await explainer.waitForTrainingCompletion();

        await expect(page.getByTestId('explain-run-panel')).toHaveCount(0);
    });

    test('falls back to the template when no model is installed', async ({ page, context }) => {
        // Deterministic regardless of a locally installed model
        await context.route('**/models/run-explainer/**', (route) =>
            route.fulfill({ status: 404 }),
        );

        const explainer = new ExplainerPage(page, DATASET_FILE);
        await explainer.navigateWithExplainer();
        await explainer.configureDataset();
        await explainer.setBasicConfiguration();
        await explainer.startTraining();
        await explainer.waitForTrainingCompletion();

        await page.getByTestId('explain-run-button').click();

        const text = page.getByTestId('explanation-text');
        await expect(text.getByRole('heading', { name: 'Training results' })).toBeVisible({
            timeout: 30000,
        });
        await expect(text.getByRole('heading', { name: 'What to try next' })).toBeVisible();
        await expect(page.getByTestId('explainer-badge')).toContainText('Template');
        await expect(page.getByTestId('explainer-fallback-reason')).toContainText(
            'model not found',
        );

        await page.getByRole('button', { name: 'Debug' }).click();
        await expect(page.getByTestId('explainer-debug')).toContainText('Validator: passed');
        await page.getByRole('button', { name: 'Good explanation' }).click();
        await expect(page.getByRole('button', { name: 'Export feedback (1)' })).toBeEnabled();
    });
});
