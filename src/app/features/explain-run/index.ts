import { lazy } from 'react';

export { isExplainerEnabled } from './config';

/** Loaded only when the explainer flag is on, so the default bundle is unchanged. */
export const ExplainRunPanel = lazy(() => import('./ui/ExplainRunPanel'));
