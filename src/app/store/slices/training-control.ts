import type { StateCreator } from 'zustand';
import type { AppStore } from '../types';
import type { TrainingState } from '@/app/shared/types';

type TrainingControlSlice = Pick<
    AppStore,
    | 'training'
    | 'setTrainingState'
    | 'resetTrainingControls'
    | 'startRun'
    | 'markRunStopped'
    | 'failRun'
>;

export const createTrainingControlSlice: StateCreator<AppStore, [], [], TrainingControlSlice> = (
    set,
) => ({
    training: {
        state: 'idle',
    },

    setTrainingState: (state) => set((prev) => ({ training: { ...prev.training, state } })),

    resetTrainingControls: (initState?: TrainingState) => ({
        training: { state: initState ?? 'init' },
    }),

    startRun: (settings) =>
        set((prev) => ({
            training: { ...prev.training, run: { settings, stoppedByUser: false } },
        })),

    markRunStopped: () =>
        set((prev) =>
            prev.training.run
                ? {
                      training: {
                          ...prev.training,
                          run: { ...prev.training.run, stoppedByUser: true },
                      },
                  }
                : prev,
        ),

    failRun: (error) =>
        set((prev) =>
            prev.training.run
                ? { training: { ...prev.training, run: { ...prev.training.run, error } } }
                : prev,
        ),
});
