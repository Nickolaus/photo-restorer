# photo-restorer

Restoring sets of digitized slides and photos, and reviewing the results until every picture is
approved. Review, attempts and adjustments belong to the planned GUI.

## Language

### Pictures

**Set**:
One input folder or inbox with its settings, results and feedback.
_Avoid_: Project, album, catalog

**Box**:
A sub-folder of a set. Its pictures often share a problem.
_Avoid_: Batch, group

**Original**:
The scan as the user supplied it. It is never changed.
_Avoid_: Source, input

**Run**:
One pass of the restoration over some or all pictures of a set.
_Avoid_: Job, batch

**Calibration**:
The first pictures of a large set, chosen for variety, that show whether the base settings fit.
_Avoid_: Test run

### Settings

**Base settings**:
What applies to a whole set or a box.
_Avoid_: Global settings

**Picture adjustment**:
A change of settings for one picture, with what, why, by whom and when.
_Avoid_: Tweak, edit

**Attempt**:
One result of a picture together with the settings that made it.
_Avoid_: Version, iteration

### Review

**To review**:
The state of a picture with a result nobody has decided on.
_Avoid_: Open, pending

**Rework**:
The state of a declined picture that waits for a change.
_Avoid_: Rejected, declined

**Approved**:
The state of a picture whose exact result a person accepted. Another result needs a new approval.
_Avoid_: Done, finished

**Accepted unseen**:
An approval given to many pictures at once, without looking at each. It stays recognizable as such.
_Avoid_: Auto-approved

**Original kept**:
The state of a picture that the user wants unrestored. It is exported in the same format as the others.
_Avoid_: Skipped

**Agent-passed**:
A label: an agent found nothing wrong. It is no approval.
_Avoid_: Agent-approved

**Needs you**:
A filter: pictures that only a person can decide on.
_Avoid_: Escalated
