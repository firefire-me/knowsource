import type { ComponentProps } from "react";
import { Card } from "@/components/ui/card";
import { cn } from "@/lib/utils";

export default function Panel({ className, ...props }: ComponentProps<"section">) {
  return (
    <Card asChild className={cn("mb-4 block min-w-0 gap-0 overflow-visible rounded-lg border border-border p-4 ring-0 [overflow-wrap:anywhere] sm:px-5 sm:py-[18px]", className)}>
      <section {...props} />
    </Card>
  );
}
