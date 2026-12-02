import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

const EMPTY_VALUE = "__empty_selection__";
type Option = { value: string; label: string; disabled?: boolean };

export default function SelectControl({ value, onValueChange, label, options, id }: {
  value: string;
  onValueChange: (value: string) => void;
  label: string;
  options: readonly Option[];
  id?: string;
}) {
  return (
    <Select value={value || EMPTY_VALUE} onValueChange={(next) => onValueChange(next === EMPTY_VALUE ? "" : next)}>
      <SelectTrigger id={id} aria-label={label} title={options.find((option) => option.value === value)?.label}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent position="popper" align="start" sideOffset={4} collisionPadding={12} aria-label={label}
        className="max-h-80 max-w-[calc(100vw-24px)] border border-border p-1 shadow-xl">
        {options.map((option) => (
          <SelectItem key={option.value} value={option.value || EMPTY_VALUE} disabled={option.disabled}
            className="min-h-10 cursor-pointer px-2 py-2 pr-8 data-[state=checked]:bg-primary/10 data-[state=checked]:text-primary">
            <span className="min-w-0 [overflow-wrap:anywhere]">{option.label}</span>
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}
