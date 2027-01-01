import { Picture } from '../set/backend';

/** The state of a picture in words, as in `GLOSSARY.md`. */
export function stateLabel(picture: Picture): string {
  switch (picture.state) {
    case 'waiting':
      return picture.version ? $localize`Original: exported in the next run` : $localize`Waiting`;
    case 'to-review':
      return $localize`To review`;
    case 'rework':
      return $localize`Rework`;
    case 'approved':
      return $localize`Approved`;
    case 'original-kept':
      return $localize`Original kept`;
    case 'failed':
      return $localize`Failed`;
  }
}
