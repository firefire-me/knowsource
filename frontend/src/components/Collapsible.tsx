import { useState, type ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Collapsible as Root, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";

interface Props {
  title: string;
  summary?: string;
  defaultOpen?: boolean;
  children: ReactNode;
}

export default function Collapsible({ title, summary, defaultOpen = false, children }: Props) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <Root open={open} onOpenChange={setOpen} className="collapsible mb-4 overflow-hidden rounded-lg border border-border bg-card">
      <CollapsibleTrigger asChild>
        <Button variant="ghost" className="collapsible-head h-auto min-h-11 w-full flex-wrap justify-start gap-x-2.5 gap-y-1 rounded-none px-4 py-3 text-left whitespace-normal sm:px-[18px]">
          <ChevronDown size={16} className={`text-primary transition-transform ${open ? "rotate-180" : ""}`} />
          <span className="font-semibold">{title}</span>
          {summary && <span className="basis-full font-mono text-xs font-normal text-muted-foreground sm:ml-1 sm:basis-auto">{summary}</span>}
          <span className="ml-auto text-xs font-normal text-muted-foreground">{open ? "收起" : "展开"}</span>
        </Button>
      </CollapsibleTrigger>
      <CollapsibleContent className="collapsible-body border-t border-border px-4 pt-1 pb-4 sm:px-[18px] [&_.section]:mb-0 [&_.section]:rounded-none [&_.section]:border-0 [&_.section]:bg-transparent [&_.section]:px-0 [&_.section]:pt-4 [&_.section]:pb-0">
        {children}
      </CollapsibleContent>
    </Root>
  );
}
