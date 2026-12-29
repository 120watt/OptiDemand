import { Badge, Card } from "../ui";
export function Planned({ label }: { label: string }) {
  return (
    <Card className="stack">
      <div>
        <Badge tone="info">Checkpoint 5B</Badge>
      </div>
      <h2>{label}</h2>
      <p>This workspace is planned for Checkpoint 5B.</p>
    </Card>
  );
}
