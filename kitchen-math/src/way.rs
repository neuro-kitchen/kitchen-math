//! Variant selectors: every operation with more than one implementation takes one, `Auto` first.
//! `Auto` picks a variant only where it was measured faster on cuda and wgpu with the same or
//! better accuracy (the rule and the numbers are in each variant's docs); the others name one.

/// Declares a selector enum with `Auto` and the named variants: `ALL`, `name`, `FromStr`,
/// `Display` and kebab-case serde names.
///
/// ```ignore
/// way! {
///     /// How the Lloyd loop runs.
///     pub enum LloydLoop {
///         /// The centres updated on the host each iteration.
///         Host = "host",
///         /// Centres stay on the device.
///         Resident = "resident",
///     }
/// }
/// ```
#[macro_export]
macro_rules! way {
    ($(#[$meta:meta])* pub enum $name:ident { $($(#[$vmeta:meta])* $variant:ident = $text:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, $crate::__serde::Serialize, $crate::__serde::Deserialize)]
        #[serde(crate = "kitchen_math::__serde", rename_all = "kebab-case")]
        pub enum $name {
            /// The measured choice (see the type's docs).
            #[default]
            Auto,
            $($(#[$vmeta])* $variant),+
        }

        impl $name {
            /// Every variant and its name.
            pub const ALL: &'static [(Self, &'static str)] = &[(Self::Auto, "auto"), $((Self::$variant, $text)),+];

            /// The variant's name.
            pub fn name(self) -> &'static str {
                Self::ALL.iter().find(|(v, _)| *v == self).map_or("auto", |(_, n)| n)
            }
        }

        impl std::str::FromStr for $name {
            type Err = String;
            fn from_str(s: &str) -> Result<Self, String> {
                Self::ALL.iter().find(|(_, n)| *n == s).map(|(v, _)| *v).ok_or_else(|| {
                    let names: Vec<&str> = Self::ALL.iter().map(|(_, n)| *n).collect();
                    format!("unknown {} {s:?}: {}", stringify!($name), names.join(", "))
                })
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.name())
            }
        }
    };
}

/// Whether `Auto` may pick a measured variant now: never while tuned choices are pinned
/// (reproducible runs keep the original).
pub fn auto_allowed() -> bool {
    !crate::compute::tuned_choices_pinned()
}

#[cfg(test)]
mod tests {
    way! {
        /// A test selector.
        pub enum Example {
            /// One.
            One = "one",
            /// Two.
            Two = "two-ways",
        }
    }

    #[test]
    fn names_round_trip() {
        for &(way, name) in Example::ALL {
            assert_eq!(name.parse::<Example>(), Ok(way));
            assert_eq!(way.to_string(), name);
        }
        assert!("three".parse::<Example>().is_err());
        assert_eq!(Example::default(), Example::Auto);
    }
}
