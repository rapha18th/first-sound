/* nzeve-probe: exercise /dev/nzeve's resource-manager contract on QNX. Prints one PASS/FAIL line per check.
 *   nonblock   waits for the first line (a score, or no-audio), then: a fresh O_NONBLOCK fd reads that line, and its next read gives EAGAIN
 *   unblock    a blocking read interrupted by SIGALRM after 1 s returns EINTR within 1.5 s
 *   commands   bad, over-long, malformed and empty commands give EINVAL; "enrol x 4" and "reset" succeed
 *   busy       65 parked readers: the 65th gets EBUSY (MAX_WAIT is 64); after the 64 are killed, a new reader parks again
 * Run against nzeved -H 60 (one score a minute), so parked readers stay parked during the checks.
 * Usage: nzeve-probe [nonblock|unblock|commands|busy|all]
 * SPDX-License-Identifier: Apache-2.0 */
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define DEV "/dev/nzeve"
static int fails;

static void check(int ok, const char *what) {
    printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) fails++;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static void on_alarm(int s) { (void)s; }

static int cmd(const char *c, size_t n) {
    int fd = open(DEV, O_WRONLY);
    if (fd < 0) return -errno;
    ssize_t r = write(fd, c, n);
    int e = r < 0 ? errno : 0;
    close(fd);
    return r < 0 ? -e : 0;
}

static void t_nonblock(void) {
    char b[256];
    int w = open(DEV, O_RDONLY);           /* block until nzeved has published at least one line (seq >= 1) */
    alarm(40);
    ssize_t r0 = read(w, b, sizeof b);
    alarm(0);
    close(w);
    check(r0 > 0, "nonblock: a blocking read returns the first line");
    int fd = open(DEV, O_RDONLY | O_NONBLOCK);
    ssize_t r1 = read(fd, b, sizeof b);
    ssize_t r2 = read(fd, b, sizeof b);
    int e2 = r2 < 0 ? errno : 0;
    close(fd);
    check(r1 > 0 && !strncmp(b, "seq=", 4), "nonblock: a fresh O_NONBLOCK reader gets the current line at once");
    check(r2 < 0 && e2 == EAGAIN, "nonblock: its next read, with nothing new, gives EAGAIN");
}

static void t_unblock(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_alarm;   /* no SA_RESTART */
    sigaction(SIGALRM, &sa, NULL);
    int fd = open(DEV, O_RDONLY);
    char b[256];
    while (1) {                  /* drain the current line so the next read parks */
        int fl = fcntl(fd, F_GETFL);
        fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        ssize_t r = read(fd, b, sizeof b);
        fcntl(fd, F_SETFL, fl);
        if (r < 0) break;
    }
    alarm(1);
    double t0 = now();
    ssize_t r = read(fd, b, sizeof b);
    int e = r < 0 ? errno : 0;
    double dt = now() - t0;
    close(fd);
    char what[128];
    snprintf(what, sizeof what, "unblock: parked read returned %s after %.2f s", r < 0 ? strerror(e) : "data", dt);
    check(r < 0 && e == EINTR && dt < 1.5, what);   /* run against nzeved -H 60: no score lands in the window */
}

static void t_commands(void) {
    char longc[200];
    memset(longc, 'a', sizeof longc);
    check(cmd("bogus", 5) == -EINVAL, "commands: unknown command gives EINVAL");
    check(cmd(longc, sizeof longc) == -EINVAL, "commands: 200-byte command gives EINVAL");
    check(cmd("enrolling", 9) == -EINVAL, "commands: \"enrolling\" gives EINVAL (no prefix match)");
    check(cmd("enrol a 4 extra", 15) == -EINVAL, "commands: trailing field gives EINVAL");
    check(cmd("enrol a bar", 11) == -EINVAL, "commands: non-integer count gives EINVAL");
    check(cmd("enrol a 4x", 10) == -EINVAL, "commands: count with trailing junk gives EINVAL");
    check(cmd("enrol a 0", 9) == -EINVAL, "commands: zero count gives EINVAL");
    check(cmd("", 0) == 0 || cmd("", 0) == -EINVAL, "commands: empty write does not crash");
    check(cmd("enrol probe 4\n", 14) == 0, "commands: \"enrol probe 4\" accepted");
    check(cmd("reset\n", 6) == 0, "commands: \"reset\" accepted");
}

static void t_busy(void) {
    pid_t kids[70];
    int nk = 0;
    for (int i = 0; i < 64; i++) {   /* park 64 readers */
        pid_t p = fork();
        if (p == 0) {
            int fd = open(DEV, O_RDONLY);
            char b[256];
            while (1) {
                int fl = fcntl(fd, F_GETFL);
                fcntl(fd, F_SETFL, fl | O_NONBLOCK);
                ssize_t r = read(fd, b, sizeof b);
                fcntl(fd, F_SETFL, fl);
                if (r < 0) break;
            }
            read(fd, b, sizeof b);
            _exit(0);
        }
        kids[nk++] = p;
    }
    sleep(1);
    int fd = open(DEV, O_RDONLY);
    char b[256];
    while (1) {
        int fl = fcntl(fd, F_GETFL);
        fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        ssize_t r = read(fd, b, sizeof b);
        fcntl(fd, F_SETFL, fl);
        if (r < 0) break;
    }
    alarm(3);
    ssize_t r = read(fd, b, sizeof b);
    int e = r < 0 ? errno : 0;
    close(fd);
    for (int i = 0; i < nk; i++) kill(kids[i], SIGKILL);
    for (int i = 0; i < nk; i++) waitpid(kids[i], NULL, 0);
    char what[128];
    snprintf(what, sizeof what, "busy: the 65th parked reader got %s", r < 0 ? strerror(e) : "data");
    check(r < 0 && e == EBUSY, what);   /* run against nzeved -H 60: the 64 stay parked */

    usleep(500000);                     /* killed readers' slots must be freed: a new reader parks, not EBUSY */
    fd = open(DEV, O_RDONLY);
    while (1) {
        int fl = fcntl(fd, F_GETFL);
        fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        ssize_t q = read(fd, b, sizeof b);
        fcntl(fd, F_SETFL, fl);
        if (q < 0) break;
    }
    alarm(1);
    double t0 = now();
    r = read(fd, b, sizeof b);
    e = r < 0 ? errno : 0;
    double dt = now() - t0;
    close(fd);
    snprintf(what, sizeof what, "busy: after the 64 are killed, a new reader parks and returns %s after %.2f s",
             r < 0 ? strerror(e) : "data", dt);
    check(r < 0 && e == EINTR && dt > 0.8, what);
}

int main(int argc, char **argv) {
    const char *which = argc > 1 ? argv[1] : "all";
    signal(SIGALRM, on_alarm);
    if (!strcmp(which, "nonblock") || !strcmp(which, "all")) t_nonblock();
    if (!strcmp(which, "unblock") || !strcmp(which, "all")) t_unblock();
    if (!strcmp(which, "commands") || !strcmp(which, "all")) t_commands();
    if (!strcmp(which, "busy") || !strcmp(which, "all")) t_busy();
    printf(fails ? "NZEVE PROBE: %d FAILED\n" : "NZEVE PROBE: ALL PASS\n", fails);
    return fails ? 1 : 0;
}
