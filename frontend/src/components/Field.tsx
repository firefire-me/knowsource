import { cloneElement, isValidElement, useId, type ReactElement, type ReactNode } from "react";
import { Label } from "@/components/ui/label";
import { cn } from "@/lib/utils";

/** A visible label and one control share an id without wrapping interactive elements in a label. */
export default function Field({ label, children, className }: {
  label: string;
  children: ReactNode;
  className?: string;
}) {
  const id = useId();
  const control = isValidElement(children)
    ? cloneElement(children as ReactElement<{ id?: string }>, { id })
    : children;
  return (
    <div className={cn("field flex min-w-0 flex-col gap-1.5", className)}>
      <Label htmlFor={id} className="text-xs leading-5 text-muted-foreground">{label}</Label>
      {control}
    </div>
  );
}
