"use client";

import {
  AlertCircle,
  BookOpen,
  ExternalLink,
  FileUp,
  RefreshCw,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import {
  deleteDocument,
  describeError,
  getDocument,
  getDocumentFileUrl,
  listDocuments,
  uploadDocument,
} from "@/lib/api";
import type { DocumentItem, DocumentStatus } from "@/lib/types";

interface UploadState {
  name: string;
  status: string;
  message: string;
  docId?: string;
}

const PAGE_SIZE = 10;

export default function DocumentsPage() {
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [keywordInput, setKeywordInput] = useState("");
  const [keyword, setKeyword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [upload, setUpload] = useState<UploadState | null>(null);
  const [reading, setReading] = useState<DocumentItem | null>(null);
  const pollTimer = useRef<ReturnType<typeof setInterval> | null>(null);

  const load = useCallback(async (targetPage: number, search: string) => {
    setLoading(true);
    setError("");
    try {
      const data = await listDocuments({
        page: targetPage,
        pageSize: PAGE_SIZE,
        keyword: search,
      });
      setDocuments(data.items);
      setTotal(data.total);
    } catch (cause) {
      setError(describeError(cause));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load(page, keyword);
  }, [load, page, keyword]);

  useEffect(
    () => () => {
      if (pollTimer.current) clearInterval(pollTimer.current);
    },
    [],
  );

  // 阅读器占满整屏，Esc 关闭比找右上角的按钮更顺手。
  useEffect(() => {
    if (!reading) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setReading(null);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [reading]);

  const startPolling = (docId: string, name: string) => {
    if (pollTimer.current) clearInterval(pollTimer.current);
    pollTimer.current = setInterval(async () => {
      try {
        const detail = await getDocument(docId);
        const item = detail.item;
        setUpload({
          name,
          docId,
          status: item.status,
          message: item.message || statusLabel(item.status),
        });
        if (item.status === "active" || item.status === "failed") {
          if (pollTimer.current) clearInterval(pollTimer.current);
          pollTimer.current = null;
          await load(page, keyword);
        }
      } catch (cause) {
        if (pollTimer.current) clearInterval(pollTimer.current);
        pollTimer.current = null;
        setError(describeError(cause));
      }
    }, 1500);
  };

  const handleFile = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    // 立刻清空 input.value，否则选择同一文件不会再次触发 change。
    event.target.value = "";
    if (!file) return;

    setError("");
    setUpload({ name: file.name, status: "uploading", message: "正在上传…" });
    try {
      const data = await uploadDocument(file);
      setUpload({
        name: file.name,
        docId: data.doc_id,
        status: data.status,
        message: data.message,
      });
      startPolling(data.doc_id, file.name);
    } catch (cause) {
      setUpload(null);
      setError(describeError(cause));
    }
  };

  const handleDelete = async (document: DocumentItem) => {
    const label = document.file_names[0] ?? document.doc_id;
    if (!window.confirm(`确定删除「${label}」及其 ${document.chunk_count} 个切片？`)) {
      return;
    }
    try {
      await deleteDocument(document.doc_id);
      await load(page, keyword);
    } catch (cause) {
      setError(describeError(cause));
    }
  };

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto w-full max-w-4xl px-4 py-8 sm:px-6 lg:py-10">
        <header className="mb-6">
          <h1 className="text-2xl font-semibold tracking-tight">文档管理</h1>
          <p className="mt-1.5 max-w-2xl text-sm leading-6 text-muted-foreground">
            上传 PDF 后自动解析、切片、向量化并入库。索引在后台串行执行，页面会自动刷新状态。
          </p>
        </header>

        <Card className="mb-4">
          <CardContent className="p-5">
            <div className="rounded-xl border border-dashed border-border bg-muted/20 px-5 py-7 text-center">
              <FileUp className="mx-auto size-6 text-muted-foreground" />
              <p className="mt-2 text-sm font-medium">上传 PDF 文档</p>
              <p className="mt-1 text-xs text-muted-foreground">
                支持 PDF。上传后请等待状态变为「可检索」再提问；重复内容会明确提示。
              </p>
              <label className="mt-4 inline-flex h-9 cursor-pointer items-center gap-2 rounded-lg bg-primary px-3.5 text-sm font-medium text-primary-foreground transition-colors hover:bg-primary/90">
                <FileUp className="size-4" />
                选择 PDF
                <input
                  type="file"
                  accept="application/pdf,.pdf"
                  className="hidden"
                  onChange={handleFile}
                />
              </label>
            </div>

            {upload && (
              <div className="mt-3 rounded-xl bg-muted/50 px-3.5 py-3 text-sm">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-medium">{upload.name}</span>
                  <Badge variant={statusMeta(upload.status).variant}>
                    {statusLabel(upload.status)}
                  </Badge>
                  {upload.docId && (
                    <span className="text-xs text-muted-foreground">
                      doc_id: {upload.docId.slice(0, 8)}…
                    </span>
                  )}
                </div>
                <p className="mt-1 text-muted-foreground">{upload.message}</p>
              </div>
            )}
          </CardContent>
        </Card>

        {error && (
          <div className="mb-4 flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
            <AlertCircle className="mt-0.5 size-4 shrink-0" />
            <span className="whitespace-pre-wrap">{error}</span>
          </div>
        )}

        <div className="mb-3 flex flex-wrap items-center gap-2">
          <form
            className="flex flex-1 items-center gap-2"
            onSubmit={(event) => {
              event.preventDefault();
              setPage(1);
              setKeyword(keywordInput.trim());
            }}
          >
            <div className="relative w-full max-w-sm">
              <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
              <Input
                value={keywordInput}
                onChange={(event) => setKeywordInput(event.target.value)}
                placeholder="按文件名、型号或 doc_id 搜索"
                className="pl-9"
              />
            </div>
            <Button type="submit" variant="outline" size="sm">
              搜索
            </Button>
          </form>
          <Button
            variant="outline"
            size="sm"
            onClick={() => void load(page, keyword)}
            disabled={loading}
          >
            <RefreshCw className={loading ? "size-4 animate-spin" : "size-4"} />
            刷新
          </Button>
        </div>

        <div className="overflow-hidden rounded-2xl border border-border bg-card">
          <div className="flex items-center justify-between border-b border-border px-4 py-2.5 text-xs text-muted-foreground">
            <span>共 {total} 份文档</span>
            <span>
              第 {page} / {totalPages} 页
            </span>
          </div>
          {documents.length === 0 ? (
            <p className="px-4 py-12 text-center text-sm text-muted-foreground">
              {loading ? "加载中…" : "暂无文档。上传一份 PDF 开始构建知识库。"}
            </p>
          ) : (
            <ul className="divide-y divide-border">
              {documents.map((document) => (
                <li
                  key={document.doc_id}
                  className="flex flex-col gap-2 px-4 py-3.5 transition-colors hover:bg-muted/30 sm:flex-row sm:items-center sm:justify-between"
                >
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="truncate text-sm font-medium">
                        {document.file_names[0] ?? "未知文件名"}
                      </span>
                      <Badge variant={statusMeta(document.status).variant}>
                        {statusLabel(document.status)}
                      </Badge>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
                      <span>{document.chunk_count} 个切片</span>
                      {document.doc_id && <span>· {document.doc_id.slice(0, 8)}…</span>}
                      {document.product_models.slice(0, 4).map((model) => (
                        <Badge key={model} variant="outline">
                          {model}
                        </Badge>
                      ))}
                      {document.product_models.length > 4 && (
                        <span>+{document.product_models.length - 4}</span>
                      )}
                    </div>
                    {document.message && document.status === "failed" && (
                      <p className="text-xs text-rose-600">{document.message}</p>
                    )}
                  </div>
                  <div className="flex shrink-0 items-center gap-2">
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => setReading(document)}
                    >
                      <BookOpen className="size-4" />
                      阅读
                    </Button>
                    <Button
                      variant="ghost"
                      size="sm"
                      className="text-muted-foreground hover:text-rose-600"
                      onClick={() => void handleDelete(document)}
                    >
                      <Trash2 className="size-4" />
                      删除
                    </Button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="mt-4 flex items-center justify-end gap-2">
          <Button
            variant="outline"
            size="sm"
            disabled={page <= 1 || loading}
            onClick={() => setPage((value) => Math.max(1, value - 1))}
          >
            上一页
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={page >= totalPages || loading}
            onClick={() => setPage((value) => value + 1)}
          >
            下一页
          </Button>
        </div>
      </div>

      {reading && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4 sm:p-8"
          onClick={() => setReading(null)}
        >
          <div
            className="flex h-[88vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl bg-card shadow-2xl"
            onClick={(event) => event.stopPropagation()}
          >
            <header className="flex shrink-0 items-center justify-between gap-2 border-b border-border px-4 py-3">
              <div className="min-w-0">
                <h2 className="truncate text-sm font-medium">
                  {reading.file_names[0] ?? reading.doc_id}
                </h2>
                <p className="text-xs text-muted-foreground">
                  原始 PDF · {reading.chunk_count} 个切片
                </p>
              </div>
              <div className="flex shrink-0 items-center gap-1">
                <a
                  href={getDocumentFileUrl(reading.doc_id)}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                >
                  <ExternalLink className="size-3.5" />
                  新窗口打开
                </a>
                <Button
                  variant="ghost"
                  size="icon"
                  aria-label="关闭阅读"
                  onClick={() => setReading(null)}
                >
                  <X className="size-4" />
                </Button>
              </div>
            </header>
            <iframe
              src={getDocumentFileUrl(reading.doc_id)}
              title={`原始文档：${reading.file_names[0] ?? reading.doc_id}`}
              className="min-h-0 flex-1 border-0 bg-muted/30"
            />
          </div>
        </div>
      )}
    </div>
  );
}

function statusLabel(status: string): string {
  switch (status) {
    case "active":
      return "可检索";
    case "indexing":
      return "索引中";
    case "queued":
      return "排队中";
    case "uploading":
      return "上传中";
    case "failed":
      return "失败";
    case "inactive":
      return "已停用";
    default:
      return status;
  }
}

function statusMeta(status: DocumentStatus | string): {
  variant: "success" | "warning" | "destructive" | "secondary" | "outline";
} {
  switch (status) {
    case "active":
      return { variant: "success" };
    case "indexing":
    case "queued":
    case "uploading":
      return { variant: "warning" };
    case "failed":
      return { variant: "destructive" };
    default:
      return { variant: "secondary" };
  }
}