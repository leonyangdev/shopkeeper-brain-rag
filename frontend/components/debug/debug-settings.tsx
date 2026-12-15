"use client";

import { SlidersHorizontal, X } from "lucide-react";
import { useRef } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import {
  ABLATION_LABELS,
  AGENTIC_FIELDS,
  type AblationSwitches,
  type AgenticParams,
} from "@/lib/types";

const switchKeys = Object.keys(ABLATION_LABELS) as Array<keyof AblationSwitches>;

/**
 * 把低频的消融和自修正选项放进弹窗，让流程图能使用整个工作区宽度。
 * 参数仍由页面持有并保存。关闭弹窗不会丢掉调整，也不会修改已执行的请求快照。
 */
export function DebugSettings({
  switches,
  agentic,
  onToggle,
  onChange,
}: {
  switches: AblationSwitches;
  agentic: AgenticParams;
  onToggle: (key: keyof AblationSwitches) => void;
  onChange: (key: keyof AgenticParams, value: number) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const enabled = switchKeys.filter((key) => switches[key]).length;

  return (
    <>
      <Button
        size="sm"
        variant="outline"
        aria-haspopup="dialog"
        onClick={() => dialog.current?.showModal()}
      >
        <SlidersHorizontal className="size-4" />
        消融开关
        <span className="tabular-nums text-muted-foreground">{enabled} / {switchKeys.length}</span>
      </Button>
      <dialog
        ref={dialog}
        aria-labelledby="debug-settings-title"
        className="m-auto w-[calc(100%-1.5rem)] max-w-2xl overflow-hidden rounded-2xl bg-background text-foreground shadow-xl backdrop:bg-black/30"
        onClick={(event) => {
          if (event.target === event.currentTarget) dialog.current?.close();
        }}
      >
        <div className="flex max-h-[88dvh] flex-col">
          <header className="flex items-center justify-between border-b px-5 py-3">
            <h2 id="debug-settings-title" className="font-semibold">消融开关</h2>
            <Button variant="ghost" size="icon" aria-label="关闭设置" onClick={() => dialog.current?.close()}>
              <X className="size-4" />
            </Button>
          </header>
          <div className="scrollbar-thin min-h-0 overflow-y-auto overscroll-contain px-5 py-3">
            <div className="grid gap-x-8 sm:grid-cols-2">
              {switchKeys.map((key) => (
                <div key={key} className="flex items-center justify-between gap-3 py-2 text-sm">
                  <span>{ABLATION_LABELS[key]}</span>
                  <Switch
                    checked={switches[key]}
                    label={ABLATION_LABELS[key]}
                    onCheckedChange={() => onToggle(key)}
                  />
                </div>
              ))}
            </div>
            <p className="mt-2 text-xs leading-5 text-muted-foreground">
              开启「限定适用手册」后，命中型号时仅检索对应手册。查询改写、HyDE 或自修正可能产生 LLM 调用费用。
            </p>
            <h3 className="mt-4 border-t pt-4 text-sm font-medium">自修正参数</h3>
            <p className="mt-1 text-xs leading-5 text-muted-foreground">
              仅在开启「自修正」时生效。参数会随请求发送，参与配置指纹计算。
            </p>
            <div className="mt-3 grid gap-x-8 gap-y-2.5 sm:grid-cols-2">
              {AGENTIC_FIELDS.map((field) => (
                <label
                  key={field.key}
                  className="flex items-center justify-between gap-2 text-sm text-muted-foreground"
                  title={field.hint}
                >
                  {field.label}
                  <Input
                    type="number"
                    min={field.min}
                    max={field.max}
                    step={field.step}
                    value={agentic[field.key]}
                    disabled={!switches.enable_self_correction}
                    onChange={(event) => onChange(field.key, Number(event.target.value))}
                    className="h-8 w-24"
                  />
                </label>
              ))}
            </div>
          </div>
          <footer className="flex items-center justify-between gap-4 border-t px-5 py-3">
            <span className="text-xs text-muted-foreground">修改自动保存，下一次检索生效。</span>
            <Button size="sm" onClick={() => dialog.current?.close()}>完成</Button>
          </footer>
        </div>
      </dialog>
    </>
  );
}
