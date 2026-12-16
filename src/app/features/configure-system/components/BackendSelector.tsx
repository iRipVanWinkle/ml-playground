import { Field, Select } from '@/app/shared/ui';
import { useBackendOptions } from '@/app/shared/backend-detection';
import { setBackend, useBackend } from '@/app/store';

export type BackendSelectorProps = {
    disabled: boolean;
};

export function BackendSelector({ disabled }: BackendSelectorProps) {
    const { options } = useBackendOptions();
    const backend = useBackend();

    return (
        <Field label="TensorFlow Backend" htmlFor="tensorflowBackendSelect">
            <Select value={backend} disabled={disabled} onValueChange={setBackend}>
                <Select.Trigger
                    id="tensorflowBackendSelect"
                    className="w-full truncate"
                    data-testid="tensorflow-backend-select"
                >
                    <Select.Value placeholder="Select TensorFlow Backend" />
                </Select.Trigger>
                <Select.Content>
                    {options.map((model) => (
                        <Select.Item key={model.value} value={model.value}>
                            {model.label}
                        </Select.Item>
                    ))}
                </Select.Content>
            </Select>
        </Field>
    );
}
