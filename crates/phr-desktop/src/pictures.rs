//! Pictures for the page:
//!
//! - `/tile/<id>/<version>/<before|after>/<level>/<x>/<y>`
//! - `/thumbnail/<id>/<version>/<before|after>`
//!
//! The version only makes sure that the browser does not show an old result from its memory. It may keep
//! what belongs to that version for sure, see [`Set::is_settled`].

use phr_service::{Set, Side};
use std::borrow::Cow;
use std::sync::Arc;
use tauri::http::{Response, StatusCode, Uri, header};

type Body = Cow<'static, [u8]>;

fn side(s: &str) -> Option<Side> {
    match s {
        "before" => Some(Side::Before),
        "after" => Some(Side::After),
        _ => None,
    }
}

fn load(set: &Set, path: &str) -> Option<Result<Vec<u8>, String>> {
    let parts: Vec<&str> = path.trim_matches('/').split('/').collect();
    Some(match parts.as_slice() {
        ["tile", id, _, s, level, x, y] => set.tile(
            id,
            side(s)?,
            level.parse().ok()?,
            x.parse().ok()?,
            y.parse().ok()?,
        ),
        ["thumbnail", id, _, s] => set.thumbnail(id, side(s)?),
        _ => return None,
    })
}

fn is_settled(set: &Set, path: &str) -> bool {
    let mut parts = path.trim_matches('/').split('/').skip(1);
    let (id, version) = (parts.next(), parts.next());
    id.zip(version).is_some_and(|(i, v)| set.is_settled(i, v))
}

pub fn respond(set: Result<Arc<Set>, String>, uri: &Uri) -> Response<Body> {
    let path = uri.path();
    let found = set.map(|s| (load(&s, path), is_settled(&s, path)));
    let keep = matches!(found, Ok((_, true)));
    let found = found.map(|(picture, _)| picture);
    let (status, kind, body) = match found {
        Ok(Some(Ok(jpeg))) => (StatusCode::OK, "image/jpeg", jpeg),
        Ok(None) => (StatusCode::BAD_REQUEST, "text/plain", Vec::new()),
        Ok(Some(Err(e))) | Err(e) => (StatusCode::NOT_FOUND, "text/plain", e.into_bytes()),
    };
    let cache = match status {
        StatusCode::OK if keep => "max-age=86400, immutable",
        _ => "no-store",
    };
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, kind)
        .header(header::CACHE_CONTROL, cache)
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .body(body.into())
        .expect("fixed headers")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_a_set_there_is_no_picture() {
        let uri = Uri::from_static("http://phr.localhost/tile/a/v/before/1/0/0");
        let r = respond(Err("no set is open".into()), &uri);
        assert_eq!(r.status(), StatusCode::NOT_FOUND);
        assert_eq!(r.headers()[header::CACHE_CONTROL], "no-store");
    }
}
