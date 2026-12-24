import { useState, type ReactNode } from "react";
import { useLanguage, type Message } from "../../language";
import { keyOf, useUIStore, type RunKey } from "../../state/uiStore";

interface Card {
  tag: string;
  node?: RunKey;
}

// A curve overlays all checked runs. A figure belongs to just one run.
export function cardKey({ tag, node }: Card) {
  return JSON.stringify(node ? ["figure", tag, keyOf(node)] : ["curve", tag]);
}

function cardLabel({ tag, node }: Card) {
  return node ? `${tag} · ${node.dataset}/${node.model}/${node.run_name}` : tag;
}

export function CollapseCardButton(card: Card) {
  const { tr } = useLanguage();
  const setCardsCollapsed = useUIStore(s => s.setCardsCollapsed);
  return (
    <button type="button" className="curve-btn collapse-card"
      title={tr("Collapse card")} aria-label={`${tr("Collapse card")} ${cardLabel(card)}`}
      onClick={event => {
        event.stopPropagation();
        const { expandedTag, setExpandedTag } = useUIStore.getState();
        if (!card.node && expandedTag === card.tag) setExpandedTag(null);
        setCardsCollapsed([cardKey(card)], true);
      }}>−</button>
  );
}

export function CardSection<T extends Card>({ id, kind, label, cards, children }: {
  id: string;
  kind: string;
  label: Message;
  cards: T[];
  children: (visible: T[]) => ReactNode;
}) {
  const { tr } = useLanguage();
  const collapsed = useUIStore(s => !!s.sectionCollapsed[id]);
  const toggleSection = useUIStore(s => s.toggleSection);
  const collapsedCards = useUIStore(s => s.collapsedCards);
  const setCardsCollapsed = useUIStore(s => s.setCardsCollapsed);
  const [showList, setShowList] = useState(false);
  const visible: T[] = [];
  const hidden: T[] = [];
  for (const card of cards) {
    (collapsedCards.has(cardKey(card)) ? hidden : visible).push(card);
  }
  const restore = (items: T[]) => {
    setCardsCollapsed(items.map(cardKey), false);
    if (collapsed) toggleSection(id);
    setShowList(false);
  };

  return (
    <section id={id} className={`curve-section curve-section-${kind}${cards.length ? "" : " is-empty"}${collapsed ? " collapsed" : ""}`}>
      <div className="card-section-heading">
        <button type="button" className="curve-section-header curve-section-toggle"
          aria-expanded={!collapsed}
          onClick={() => { setShowList(false); toggleSection(id); }}>
          <span className="curve-section-caret">{collapsed ? "▸" : "▾"}</span>
          <span className="curve-section-label">{tr(label)}</span>
          {cards.length > 0 && <span className="curve-section-count">
            {hidden.length > 0 ? `${visible.length} / ${cards.length}` : cards.length}
          </span>}
        </button>
        {hidden.length > 0 && (
          <button type="button" className="curve-btn collapsed-cards-toggle"
            aria-expanded={showList} aria-controls={`${id}-collapsed-cards`}
            onClick={() => setShowList(!showList)}>
            {tr("Collapsed")} {hidden.length} <span aria-hidden="true">{showList ? "▴" : "▾"}</span>
          </button>
        )}
      </div>
      {hidden.length > 0 && (
        <div className="collapsed-cards" id={`${id}-collapsed-cards`} hidden={!showList}>
          {showList && <>
            <button type="button" className="curve-btn" onClick={() => restore(hidden)}>{tr("Restore all")}</button>
            {hidden.map(card => (
              <button type="button" key={cardKey(card)} className="curve-btn restore-card"
                aria-label={`${tr("Restore")} ${cardLabel(card)}`} onClick={() => restore([card])}>
                + {cardLabel(card)}
              </button>
            ))}
          </>}
        </div>
      )}
      {!collapsed && children(visible)}
    </section>
  );
}
