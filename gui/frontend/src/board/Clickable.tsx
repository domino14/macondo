import type { ReactNode } from "react";

// Something on the board that does something when clicked (the rack): a
// pointer over it, and the click kept from what's behind it.
export function Clickable({ onClick, children }: { onClick?: () => void; children: ReactNode }) {
  if (!onClick) return <>{children}</>;
  return (
    <group
      onClick={(e) => {
        e.stopPropagation();
        // A drag (the loose camera's) isn't a click.
        if (e.delta > 4) return;
        onClick();
      }}
      onPointerOver={(e) => {
        e.stopPropagation();
        document.body.style.cursor = "pointer";
      }}
      onPointerOut={() => (document.body.style.cursor = "")}
    >
      {children}
    </group>
  );
}
