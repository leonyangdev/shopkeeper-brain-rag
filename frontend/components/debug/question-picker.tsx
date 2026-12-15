"use client";

import { BookOpen, Check, ChevronDown, RefreshCw, Search, X } from "lucide-react";
import { useEffect, useRef, useState, type KeyboardEvent } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { describeError, getRetrievalQuestions } from "@/lib/api";
import type { RetrievalQuestion } from "@/lib/types";
import { cn } from "@/lib/utils";

// 题数来自当前服务的题库。这里只定义展示顺序和中文名，切换评测集无需再同步一份题面。
const DIMENSIONS: Record<string, { label: string; color: string }> = {
  single_hop: { label: "单跳事实", color: "bg-sky-50 text-sky-800" },
  multi_hop: { label: "多跳推理", color: "bg-violet-50 text-violet-800" },
  exact_code: { label: "型号 / 故障码", color: "bg-amber-50 text-amber-900" },
  table_figure: { label: "表格与图片", color: "bg-teal-50 text-teal-800" },
  out_of_scope: { label: "超出范围", color: "bg-rose-50 text-rose-800" },
};

const SPLITS: Record<string, string> = { dev: "开发集", test: "测试集" };

function QuestionLabels({ item }: { item: RetrievalQuestion }) {
  const dimension = DIMENSIONS[item.dimension];
  return (
    <span className="inline-flex shrink-0 items-center gap-2 whitespace-nowrap text-xs">
      <span className="font-mono text-muted-foreground">{item.id}</span>
      <span className={cn("rounded-md px-2 py-1 font-medium", dimension?.color ?? "bg-muted")}>
        {dimension?.label ?? item.dimension}
      </span>
      <span className="text-muted-foreground">{SPLITS[item.split] ?? item.split}</span>
    </span>
  );
}

// 中文输入法可能输出全角型号。只归一化检索词，带回输入框的始终是题库原文。
function normalize(text: string): string {
  return text.normalize("NFKC").trim().toLowerCase();
}

/**
 * 在选中前展示题型、划分和完整题面。过滤只作用于浏览器中的题目列表，
 * onSelect 只传正文，避免把题型、题号或测试集标记带入检索请求。
 */
export function QuestionPicker({
  value,
  disabled,
  onSelect,
}: {
  value: string;
  disabled: boolean;
  onSelect: (question: string) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const results = useRef<HTMLUListElement>(null);
  const [open, setOpen] = useState(false);
  const [questions, setQuestions] = useState<RetrievalQuestion[]>([]);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [keyword, setKeyword] = useState("");
  const [dimension, setDimension] = useState("");
  const [split, setSplit] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    getRetrievalQuestions(controller.signal)
      .then(setQuestions)
      .catch((cause) => {
        if (!controller.signal.aborted) setError(describeError(cause));
      });
    return () => controller.abort();
  }, [retry]);

  // 题型按钮上的数量跟随关键词和题集变化，方便在切换题型前知道还有多少题。
  const term = normalize(keyword);
  const candidates = questions.filter(
    (item) =>
      (!split || item.split === split) &&
      (!term || normalize(`${item.id} ${item.question}`).includes(term)),
  );
  const matches = dimension
    ? candidates.filter((item) => item.dimension === dimension)
    : candidates;
  // 手动编辑后不再沿用之前的标记，防止自拟问题被当作原题。
  const selected = questions.find((item) => item.question === value);

  useEffect(() => {
    // 关闭时不渲染 80 行按钮，避免每个回答增量都要更新隐藏的列表。
    // 重新打开时把上次选择滚入可视区，方便连续查看相邻题目。
    if (open) {
      results.current?.querySelector('[aria-current="true"]')?.scrollIntoView({ block: "nearest" });
    }
  }, [open]);

  useEffect(() => {
    // 过滤会复用同一个滚动列表。在列表底部搜索时，第一条命中也应可见。
    results.current?.scrollTo({ top: 0 });
  }, [dimension, keyword, split]);

  function choose(item: RetrievalQuestion) {
    dialog.current?.close();
    // 保留题型和题集便于连续调试，但下一次选题不应被上次的题号限制。
    setKeyword("");
    onSelect(item.question);
  }

  function clearFilters() {
    setKeyword("");
    setSplit("");
    setDimension("");
    search.current?.focus();
  }

  function handleSearchKey(event: KeyboardEvent<HTMLInputElement>) {
    // 拼音候选也用回车上屏。组合输入结束前不能替用户选中第一道题。
    if (event.nativeEvent.isComposing || !matches.length) return;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      results.current?.querySelector("button")?.focus();
    } else if (event.key === "Enter" && matches.length === 1) {
      event.preventDefault();
      choose(matches[0]);
    }
  }

  return (
    <>
      {selected && (
        <span className="order-last w-full sm:order-none sm:w-auto">
          <QuestionLabels item={selected} />
        </span>
      )}
      <Button
        size="sm"
        variant="outline"
        className="ml-auto"
        aria-haspopup="dialog"
        disabled={disabled}
        onClick={() => {
          setOpen(true);
          dialog.current?.showModal();
          // 触屏上默认弹出软键盘会挡住题目，先让用户浏览分类。
          if (window.matchMedia("(pointer: fine)").matches) search.current?.focus();
        }}
      >
        <BookOpen className="size-4" />
        从题库选择
        {questions.length > 0 && <span className="text-muted-foreground">{questions.length} 题</span>}
        <ChevronDown className="size-3.5 text-muted-foreground" />
      </Button>

      <dialog
        ref={dialog}
        onClose={() => setOpen(false)}
        aria-labelledby="question-picker-title"
        className="m-auto w-[calc(100%-1.5rem)] max-w-3xl overflow-hidden rounded-2xl bg-background text-foreground shadow-xl backdrop:bg-black/30"
        onClick={(event) => {
          if (event.target === event.currentTarget) dialog.current?.close();
        }}
      >
        <div className="flex h-[min(84dvh,680px)] flex-col">
          <header className="space-y-3 border-b px-4 pt-3 pb-4 sm:px-5">
            <div className="flex items-center justify-between">
              <h2 id="question-picker-title" className="font-semibold">选择评测题</h2>
              <Button variant="ghost" size="icon" aria-label="关闭题库" onClick={() => dialog.current?.close()}>
                <X className="size-4" />
              </Button>
            </div>
            <div className="flex gap-2">
              <div className="relative min-w-0 flex-1">
                <Search className="pointer-events-none absolute top-2.5 left-3 size-4 text-muted-foreground" />
                <Input
                  ref={search}
                  type="search"
                  aria-label="搜索题号、型号或问题关键词"
                  placeholder="搜题号、型号或关键词"
                  value={keyword}
                  onChange={(event) => setKeyword(event.target.value)}
                  onKeyDown={handleSearchKey}
                  className="pl-9"
                />
              </div>
              <select
                className="rounded-xl border bg-background px-2 text-sm focus-visible:ring-2 focus-visible:ring-ring/30"
                aria-label="题集划分"
                value={split}
                onChange={(event) => setSplit(event.target.value)}
              >
                <option value="">全部题集</option>
                {Object.entries(SPLITS).map(([key, label]) => (
                  <option key={key} value={key}>
                    {label} {questions.filter((item) => item.split === key).length}
                  </option>
                ))}
              </select>
            </div>
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="按题型筛选">
              {["", ...Object.keys(DIMENSIONS)].map((key) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={dimension === key}
                  onClick={() => setDimension(key)}
                  className="rounded-lg bg-muted px-2.5 py-1.5 text-xs font-medium transition-colors hover:bg-foreground/10 aria-pressed:bg-foreground aria-pressed:text-background"
                >
                  {key ? DIMENSIONS[key].label : "全部"}{" "}
                  <span className="ml-1.5 tabular-nums opacity-80">
                    {key ? candidates.filter((item) => item.dimension === key).length : candidates.length}
                  </span>
                </button>
              ))}
            </div>
          </header>
          {error ? (
            <div role="alert" className="m-auto space-y-3 p-4 text-center text-sm text-muted-foreground">
              <p>{error}，也可以关闭题库手动输入。</p>
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  setError("");
                  setRetry((count) => count + 1);
                }}
              >
                <RefreshCw className="size-3.5" />重新加载
              </Button>
            </div>
          ) : questions.length === 0 ? (
            <p role="status" className="m-auto text-sm text-muted-foreground">正在读取题库…</p>
          ) : matches.length === 0 ? (
            <div className="m-auto space-y-3 text-center text-sm text-muted-foreground">
              <p>没有符合条件的题目</p>
              <Button size="sm" variant="outline" onClick={clearFilters}>
                清空筛选
              </Button>
            </div>
          ) : (
            <ul
              ref={results}
              aria-label="评测题目"
              className="scrollbar-thin min-h-0 flex-1 divide-y overflow-y-auto overscroll-contain"
            >
              {open && matches.map((item, index) => (
                <li key={item.id}>
                  <button
                    type="button"
                    aria-current={selected?.id === item.id}
                    className="flex w-full flex-col gap-1.5 px-4 py-3 text-left text-sm leading-6 transition-colors hover:bg-muted/70 focus-visible:bg-muted focus-visible:outline-none aria-current:bg-muted sm:flex-row sm:items-start sm:gap-4 sm:px-5"
                    onClick={() => choose(item)}
                    onKeyDown={(event) => {
                      if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
                      event.preventDefault();
                      const next = index + (event.key === "ArrowDown" ? 1 : -1);
                      if (next < 0) search.current?.focus();
                      else results.current?.querySelectorAll("button")[next]?.focus();
                    }}
                  >
                    <span className="flex items-center gap-2 sm:w-48 sm:shrink-0">
                      <QuestionLabels item={item} />
                      {selected?.id === item.id && <Check aria-label="当前题目" className="size-4 shrink-0" />}
                    </span>
                    <span className="min-w-0 wrap-anywhere">{item.question}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
          <footer className="flex shrink-0 items-center justify-between gap-2 border-t px-4 py-3 text-xs text-muted-foreground sm:px-5">
            <span className="flex shrink-0 items-center gap-3">
              <span role="status" className="tabular-nums">共 {matches.length} 题</span>
              {matches.length > 0 && (keyword || dimension || split) && (
                <button type="button" className="underline underline-offset-4" onClick={clearFilters}>
                  清空筛选
                </button>
              )}
            </span>
            <span>选题只填入问题，可继续编辑。</span>
          </footer>
        </div>
      </dialog>
    </>
  );
}
