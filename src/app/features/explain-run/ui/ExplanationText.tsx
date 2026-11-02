type Block = { kind: 'heading' | 'paragraph'; text: string } | { kind: 'list'; items: string[] };

/** Renders only what the explainer emits: "## " headings, "- " bullets and paragraphs. */
function parse(text: string): Block[] {
    const blocks: Block[] = [];
    for (const raw of text.split('\n')) {
        const line = raw.trim();
        if (!line) continue;
        if (line.startsWith('## ')) {
            blocks.push({ kind: 'heading', text: line.slice(3) });
        } else if (line.startsWith('- ')) {
            const last = blocks.at(-1);
            if (last?.kind === 'list') last.items.push(line.slice(2));
            else blocks.push({ kind: 'list', items: [line.slice(2)] });
        } else {
            blocks.push({ kind: 'paragraph', text: line });
        }
    }
    return blocks;
}

export function ExplanationText({ text }: { text: string }) {
    return (
        <div className="flex flex-col gap-2 text-sm" data-testid="explanation-text">
            {parse(text).map((block, index) => {
                switch (block.kind) {
                    case 'heading':
                        return (
                            <h4 key={index} className="mt-2 font-semibold first:mt-0">
                                {block.text}
                            </h4>
                        );
                    case 'list':
                        return (
                            <ul key={index} className="list-disc space-y-1 pl-5">
                                {block.items.map((item, i) => (
                                    <li key={i}>{item}</li>
                                ))}
                            </ul>
                        );
                    default:
                        return (
                            <p key={index} className="leading-relaxed">
                                {block.text}
                            </p>
                        );
                }
            })}
        </div>
    );
}
