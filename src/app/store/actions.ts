import { useAppStore } from './store';

export const {
    switchTask,

    setDataset,

    setNormalization,
    setTransformations,

    setModelType,
    updateModelSettings,

    setBackend,
    setRandomSeed,

    setTrainingState,
    startRun,
    markRunStopped,
    failRun,
    setTrainingReport,

    snapshotTrainingSettings,

    setUserExampleInputs,
    setUserExamplePrediction,
    resetUserExample,
} = useAppStore.getState();
