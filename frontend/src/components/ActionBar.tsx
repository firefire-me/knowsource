import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

export default function ActionBar({ className, ...props }: ComponentProps<"div">) {
  return <div className={cn("flex min-w-0 flex-wrap items-end gap-3", className)} {...props} />;
}
