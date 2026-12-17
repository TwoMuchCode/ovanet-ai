import type { ReactNode } from "react";

export function Brand({ decorative = false }: { decorative?: boolean }) {
  const artwork = (
    <picture className="brand">
      <source media="(max-width: 380px)" srcSet="/brand/ovanet-mark.svg" />
      <img src="/brand/ovanet-lockup.svg" alt="" />
    </picture>
  );
  return decorative ? (
    artwork
  ) : (
    <a href="#home" aria-label="OvaNet home">
      {artwork}
    </a>
  );
}

export function Loading({ children }: { children: ReactNode }) {
  return (
    <p role="status" className="loading">
      <img src="/brand/ovanet-mark.svg" alt="" width="26" height="26" />
      {children}
    </p>
  );
}
