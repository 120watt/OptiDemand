import {
  forwardRef,
  type ComponentPropsWithoutRef as Props,
  type ReactNode,
  type ReactElement,
} from "react";
import * as D from "@radix-ui/react-dialog";
import * as T from "@radix-ui/react-tooltip";
import * as M from "@radix-ui/react-dropdown-menu";
import * as R from "@radix-ui/react-tabs";
import { X } from "lucide-react";
import { ApiRequestError } from "../../api/client";
export const Button = forwardRef<
  HTMLButtonElement,
  Props<"button"> & { variant?: "primary" | "ghost" | "secondary" }
>(({ className = "", variant = "secondary", ...props }, ref) => (
  <button
    type="button"
    ref={ref}
    className={"btn " + variant + " " + className}
    {...props}
  />
));
Button.displayName = "Button";
export const Input = forwardRef<HTMLInputElement, Props<"input">>(
  (props, ref) => <input ref={ref} {...props} />,
);
Input.displayName = "Input";
export const Select = forwardRef<HTMLSelectElement, Props<"select">>(
  (props, ref) => <select ref={ref} {...props} />,
);
Select.displayName = "Select";
export function Card({ className = "", ...props }: Props<"section">) {
  return <section className={"card " + className} {...props} />;
}
type Tone = "positive" | "warning" | "negative" | "info" | "neutral";
export function Badge({
  tone = "neutral",
  children,
}: {
  tone?: Tone;
  children: ReactNode;
}) {
  return <span className={"badge " + tone}>{children}</span>;
}
export function AlertBanner({
  tone = "warning",
  children,
}: {
  tone?: Tone;
  children: ReactNode;
}) {
  return (
    <div role="alert" className={"banner " + tone}>
      {children}
    </div>
  );
}
export function ErrorState({
  error,
  retry,
}: {
  error: Error;
  retry: () => void;
}) {
  return (
    <AlertBanner tone="negative">
      <p>{error.message}</p>
      {error instanceof ApiRequestError && (
        <>
          {error.request_id && <small>Request ID {error.request_id}</small>}
          {error.details.map((d, i) => d.hint && <p key={i}>{d.hint}</p>)}
        </>
      )}
      <Button onClick={retry}>Retry</Button>
    </AlertBanner>
  );
}
export function Skeleton() {
  return <div role="status" aria-label="Loading" className="skeleton" />;
}
export function EmptyState({
  title,
  children,
}: {
  title: string;
  children?: ReactNode;
}) {
  return (
    <div className="empty">
      <h2>{title}</h2>
      {children}
    </div>
  );
}
export function Tabs({
  items,
  value,
  onValueChange,
}: {
  value?: string;
  onValueChange?: (value: string) => void;
  items: { label: string; content: ReactNode }[];
}) {
  return (
    <R.Root
      value={value}
      onValueChange={onValueChange}
      defaultValue={items[0]?.label}
    >
      <R.List className="row wrap">
        {items.map((i) => (
          <R.Trigger className="btn" key={i.label} value={i.label}>
            {i.label}
          </R.Trigger>
        ))}
      </R.List>
      {items.map((i) => (
        <R.Content key={i.label} value={i.label}>
          {i.content}
        </R.Content>
      ))}
    </R.Root>
  );
}
type Modal = {
  title: string;
  open: boolean;
  onClose: () => void;
  children: ReactNode;
};
export function Dialog({
  title,
  open,
  onClose,
  children,
  side,
}: Modal & { side?: "left" | "right" }) {
  return (
    <D.Root
      open={open}
      onOpenChange={(v: boolean) => {
        if (!v) onClose();
      }}
    >
      <D.Portal>
        <D.Overlay className="overlay" />
        <D.Content
          aria-describedby={undefined}
          className={"modal " + (side ?? "center")}
        >
          <div className="row spread">
            <D.Title>{title}</D.Title>
            <D.Close asChild>
              <Button variant="ghost" aria-label="Close">
                <X />
              </Button>
            </D.Close>
          </div>
          {children}
        </D.Content>
      </D.Portal>
    </D.Root>
  );
}
export function Drawer({
  side = "right",
  ...props
}: Modal & { side?: "left" | "right" }) {
  return <Dialog side={side} {...props} />;
}
export function Tooltip({
  label,
  children,
}: {
  label: string;
  children: ReactElement;
}) {
  return (
    <T.Provider delayDuration={250}>
      <T.Root>
        <T.Trigger asChild>{children}</T.Trigger>
        <T.Portal>
          <T.Content className="tip" sideOffset={6}>
            {label}
          </T.Content>
        </T.Portal>
      </T.Root>
    </T.Provider>
  );
}
export function DropdownMenu({
  trigger,
  children,
}: {
  trigger: ReactElement;
  children: ReactNode;
}) {
  return (
    <M.Root>
      <M.Trigger asChild>{trigger}</M.Trigger>
      <M.Portal>
        <M.Content className="popover" sideOffset={6}>
          {children}
        </M.Content>
      </M.Portal>
    </M.Root>
  );
}
export const MenuItem = M.Item;
export function KpiCard({
  label,
  value,
  delta,
}: {
  label: string;
  value: ReactNode;
  delta?: { percent: number; comparison: string; tone?: Tone };
}) {
  return (
    <Card>
      <span className="secondary-text">{label}</span>
      <div className="kpi tabular-nums">{value}</div>
      {delta && Number.isFinite(delta.percent) && delta.comparison.trim() && (
        <Tooltip label={delta.comparison}>
          <span tabIndex={0}>
            <Badge tone={delta.tone}>
              {delta.percent > 0 ? "+" : ""}
              {delta.percent}%
            </Badge>
          </span>
        </Tooltip>
      )}
    </Card>
  );
}
