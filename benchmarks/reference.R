# Base R reference. All files use little-endian FP64 in row-major order.
name <- commandArgs(trailingOnly = TRUE)[1]
f <- file(file.path("target", paste0(name, ".bin")), "rb")
take <- function(n) readBin(f, "double", n, endian = "little")
if (name == "local") {
    columns <- list()
    repeat {
        n <- take(1)
        if (!length(n)) break
        columns[[length(columns)+1]] <- list(scale=take(1), x=take(n), firm=take(n))
    }
    run <- function() {
        unlist(lapply(columns, function(col) {
            near <- abs(outer(col$x, col$x, "-")) < col$scale
            own <- rowSums(near & outer(col$firm, col$firm, "=="))
            rbind(own-1, rowSums(near)-own)
        }))
    }
} else if (name == "dense") {
    n <- take(1)
    q <- take(n)
    a <- matrix(take(n*n), n, byrow = TRUE)
    margins <- matrix(take(n*10000), n)
    run <- function() {
        out <- matrix(0, n, 10000)
        for (i in seq_len(10000)) out[,i] <- q + a %*% margins[,i]
        out
    }
} else if (name == "grouped") {
    n <- take(1)
    firms <- take(1)
    ends <- take(firms)
    q <- take(n)
    group <- rep(seq_len(firms), diff(c(0, ends)))
    m <- array(take(n*10000), c(16,n,625))
    run <- function() {
        out <- m
        for (block in seq_len(625)) {
            rows <- t(m[,,block])
            sums <- rowsum(q * rows, group, reorder = FALSE)
            out[,,block] <- t(q * (1 - (rows - sums[group,])))
        }
        out
    }
} else {
    markets <- list()
    repeat {
        n <- take(1)
        if (!length(n)) break
        r <- take(1)
        markets[[length(markets)+1]] <- list(w = take(r), mu = matrix(take(r*n), n),
                                             q = take(n), initial = take(n))
    }
    run <- function() {
        unlist(lapply(markets, function(m) {
            base <- m$initial
            for (i in seq_len(16)) {
                scale <- m$w / (1 + drop(crossprod(m$mu, base)))
                base <- base * (m$q / (base * drop(m$mu %*% scale)))
            }
            base
        }))
    }
}
close(f)
passes <- if (name == "local") 64 else 1
for (pass in seq_len(passes)) out <- run()
times <- numeric(9)
for (i in seq_along(times)) {
    start <- Sys.time()
    for (pass in seq_len(passes)) out <- run()
    times[i] <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000
}
writeBin(as.double(out), "target/R.bin", endian = "little")
cat("[", paste(sprintf("%.17g", times), collapse = ","), "]")
