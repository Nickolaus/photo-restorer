import {
  afterNextRender,
  Component,
  computed,
  contentChild,
  Directive,
  ElementRef,
  inject,
  input,
  signal,
  TemplateRef,
  viewChild,
} from '@angular/core';
import { NgTemplateOutlet } from '@angular/common';
import { defaultRangeExtractor, injectVirtualizer } from '@tanstack/angular-virtual';

export interface ListItem {
  id: string;
}

/** The template of one row: `<ng-template [phrRow]="items()" let-item>`. */
@Directive({ selector: 'ng-template[phrRow]' })
export class Row<T extends ListItem> {
  readonly phrRow = input.required<readonly T[]>();
  readonly template = inject<TemplateRef<{ $implicit: T }>>(TemplateRef);

  static ngTemplateContextGuard<T extends ListItem>(
    _: Row<T>,
    context: unknown,
  ): context is { $implicit: T } {
    return context !== undefined;
  }
}

/** Tells the list how high its row really is. */
@Directive({ selector: '[phrMeasure]' })
export class Measure {
  readonly phrMeasure = input.required<(row: HTMLElement) => void>();

  constructor() {
    const row = inject<ElementRef<HTMLElement>>(ElementRef).nativeElement;
    afterNextRender(() => this.phrMeasure()(row));
  }
}

/**
 * A list of thousands of rows that only draws the visible ones. It stays at the same picture when
 * rows are added or removed, and keeps the row with the focus, so nothing typed there is lost. The
 * only place that uses TanStack Virtual.
 */
@Component({
  selector: 'phr-virtual-list',
  imports: [Measure, NgTemplateOutlet],
  host: { class: 'block' },
  template: `
    <div
      #scroller
      class="h-full overflow-y-auto"
      style="overflow-anchor: none"
      role="feed"
      [attr.aria-label]="label()"
      (focusin)="focusIn($event)"
      (focusout)="focused.set(null)"
    >
      <div class="relative" [style.height.px]="virtualizer.getTotalSize()">
        @for (v of virtualizer.getVirtualItems(); track v.key) {
          <article
            class="absolute inset-x-0 top-0"
            [style.transform]="'translateY(' + v.start + 'px)'"
            [attr.data-index]="v.index"
            [attr.data-id]="items()[v.index].id"
            [attr.aria-posinset]="v.index + 1"
            [attr.aria-setsize]="items().length"
            [phrMeasure]="measure"
          >
            <ng-container
              [ngTemplateOutlet]="row().template"
              [ngTemplateOutletContext]="{ $implicit: items()[v.index] }"
            />
          </article>
        }
      </div>
    </div>
  `,
})
export class VirtualList<T extends ListItem> {
  readonly label = input.required<string>();
  /** height of a row in rem before it is measured */
  readonly rowHeight = input.required<number>();
  /** the row to begin with */
  readonly start = input<string | null>(null);

  protected readonly row = contentChild.required<Row<T>>(Row);
  protected readonly items = computed(() => this.row().phrRow());
  protected readonly focused = signal<string | null>(null);
  private readonly scroller = viewChild<ElementRef<HTMLElement>>('scroller');
  private readonly pinned = computed(() => this.indexOf(this.focused()));

  protected readonly virtualizer = injectVirtualizer<HTMLElement, HTMLElement>(() => {
    const items = this.items();
    const pinned = this.pinned();
    const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
    const height = this.rowHeight() * rem;
    return {
      scrollElement: this.scroller(),
      count: items.length,
      estimateSize: () => height,
      getItemKey: (i) => items[i].id,
      overscan: 4,
      anchorTo: 'end',
      rangeExtractor: (range) => {
        const rows = defaultRangeExtractor(range);
        if (pinned < 0 || rows.includes(pinned)) return rows;
        return [...rows, pinned].sort((a, b) => a - b);
      },
    };
  });

  protected readonly measure = (row: HTMLElement) => this.virtualizer.measureElement(row);

  constructor() {
    afterNextRender(() => {
      const start = this.indexOf(this.start());
      if (start >= 0) this.virtualizer.scrollToIndex(start, { align: 'center' });
    });
  }

  protected focusIn(e: FocusEvent): void {
    const row = (e.target as HTMLElement).closest<HTMLElement>('[data-id]');
    this.focused.set(row?.dataset['id'] ?? null);
  }

  private indexOf(id: string | null): number {
    return id === null ? -1 : this.items().findIndex((i) => i.id === id);
  }
}
