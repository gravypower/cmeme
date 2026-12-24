/// Why a request could not be completed.
#[derive(Debug)]
pub enum Error {
    /// The input was unusable; the message is shown to the user.
    Invalid(String),
    /// A model has to be downloaded first; the message is shown to the user.
    NotInstalled(String),
    /// Our fault: logged, never shown.
    Internal(anyhow::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

pub fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(message.into()))
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Invalid(m) | Error::NotInstalled(m) => f.write_str(m),
            Error::Internal(e) => write!(f, "{e:#}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<anyhow::Error> for Error {
    fn from(e: anyhow::Error) -> Self {
        Error::Internal(e)
    }
}

impl From<ort::Error> for Error {
    fn from(e: ort::Error) -> Self {
        Error::Internal(e.into())
    }
}
