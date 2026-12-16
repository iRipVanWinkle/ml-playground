import { useBackendDetection } from './useBackendDetection';
import { AVAILABLE_BACKENDS, BACKEND_LABELS } from './backend-config';

export const useBackendOptions = () => {
    const { backendInfo, isLoading } = useBackendDetection();
    const { supported = [], current } = backendInfo;
    const defaultLabel = current ? (BACKEND_LABELS[current] ?? current) : undefined;

    const options = [
        { value: 'auto', label: defaultLabel ? `Default (${defaultLabel})` : 'Default' },
        ...AVAILABLE_BACKENDS.filter(({ value }) => supported.includes(value)),
    ];

    return { options, defaultLabel, isLoading };
};
