import { useLanguage } from "../language";
import { useEffect, useRef, useState } from "react";
import { type ExperimentNote, useUIStore } from "../state/uiStore";

export function NotesSection() {
  const { tr } = useLanguage();
  const notes = useUIStore((s) => s.notes);
  const setNotes = useUIStore((s) => s.setNotes);
  const sectionCollapsed = useUIStore((s) => s.sectionCollapsed);
  const toggleSection = useUIStore((s) => s.toggleSection);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<ExperimentNote | null>(null);
  const sectionRef = useRef<HTMLElement | null>(null);
  const collapsed = !!sectionCollapsed.notes;

  useEffect(() => {
    if (!expandedId) return;
    const collapseOnOutsideClick = (event: MouseEvent) => {
      if (sectionRef.current && !sectionRef.current.contains(event.target as Node)) setExpandedId(null);
    };
    window.addEventListener("mousedown", collapseOnOutsideClick);
    return () => window.removeEventListener("mousedown", collapseOnOutsideClick);
  }, [expandedId]);

  const updateNote = (id: string, patch: Partial<ExperimentNote>) => {
    setNotes(notes.map((note) => note.id === id ? { ...note, ...patch } : note));
  };
  const addNote = () => {
    const note = { id: crypto.randomUUID(), title: tr("Untitled note"), content: "" };
    setNotes([...notes, note]);
    setExpandedId(note.id);
  };

  return (
    <section ref={sectionRef} id="notes" className={`curve-section curve-section-notes${collapsed ? " collapsed" : ""}`}>
      <button
        type="button"
        className="curve-section-header curve-section-toggle"
        aria-expanded={!collapsed}
        onClick={() => toggleSection("notes")}
      >
        <span className="curve-section-caret">{collapsed ? "▸" : "▾"}</span>
        <span className="curve-section-label">{tr("Notes")}</span>
      </button>
      {!collapsed && (
        <div className="notes-grid">
          {notes.map((note) => {
            const expanded = note.id === expandedId;
            return (
              <article
                key={note.id}
                className={`note-card${expanded ? " expanded" : ""}`}
                onClick={() => setExpandedId(note.id)}
              >
                {expanded ? (
                  <>
                    <div className="note-card-title-row">
                      <input
                        className="note-card-title-input"
                        value={note.title}
                        onChange={(event) => updateNote(note.id, { title: event.target.value })}
                        onClick={(event) => event.stopPropagation()}
                        aria-label={tr("Note title")}
                      />
                      <button type="button" className="note-delete-btn" onClick={(event) => { event.stopPropagation(); setDeleteTarget(note); }}>{tr("Delete")}</button>
                    </div>
                    <textarea
                      className="note-card-content"
                      value={note.content}
                      onChange={(event) => updateNote(note.id, { content: event.target.value })}
                      onClick={(event) => event.stopPropagation()}
                      placeholder={tr("Write notes, decisions, and updates...")}
                      aria-label={tr("Note content")}
                    />
                  </>
                ) : (
                  <h3 className="note-card-title">{note.title || tr("Untitled note")}</h3>
                )}
              </article>
            );
          })}
          <button type="button" className="note-card note-add-card" onClick={addNote}>
            <span className="note-add-symbol">+</span>
            <span>{tr("Add New")}</span>
          </button>
        </div>
      )}
      {deleteTarget && (
        <div className="note-dialog-backdrop" role="presentation" onMouseDown={() => setDeleteTarget(null)}>
          <div className="note-dialog" role="dialog" aria-modal="true" aria-labelledby="delete-note-title" onMouseDown={(event) => event.stopPropagation()}>
            <h3 id="delete-note-title">{tr("Delete note?")}</h3>
            <p>{tr("Delete “")}{deleteTarget.title || tr("Untitled note")}{tr("”? This cannot be undone.")}</p>
            <div className="note-dialog-actions">
              <button type="button" className="curve-btn" onClick={() => setDeleteTarget(null)}>{tr("Cancel")}</button>
              <button type="button" className="note-delete-btn" onClick={() => {
                setNotes(notes.filter((note) => note.id !== deleteTarget.id));
                setExpandedId(null);
                setDeleteTarget(null);
              }}>{tr("Delete")}</button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
