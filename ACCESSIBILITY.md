# Accessibility

Accessibility is an important part of the `nlqueries` project. We aim to provide an inclusive experience that enables everyone to use, understand, navigate, and contribute to the project, regardless of their abilities, devices, or assistive technologies.

We believe that accessibility is a shared responsibility and should be considered throughout the design, development, testing, and maintenance of the project.

This document outlines our accessibility goals, contributor expectations, issue-reporting process, and approach to continuous improvement.

## Priorities

We aim to align with the [Web Content Accessibility Guidelines (WCAG) 2.2 Level AA](https://www.w3.org/TR/WCAG22/) wherever applicable. This is an accessibility goal and does not represent a verified claim of conformance.

Our accessibility priorities include:

- **Keyboard accessibility:** Enable users to navigate, interact with components, submit queries, and access results without requiring a mouse.
- **Screen reader compatibility:** Provide meaningful labels, semantic structure, and accessible announcements for dynamic content.
- **Visual accessibility:** Maintain sufficient color contrast, visible focus indicators, and readable text.
- **Query accessibility:** Ensure query inputs, suggestions, validation messages, and submission controls are understandable and accessible.
- **Accessible results:** Present query results, tables, and visualizations in formats that can be understood using assistive technologies.
- **Clear communication:** Use descriptive labels, understandable instructions, and actionable error messages.
- **Responsive design:** Support different screen sizes, browser zoom levels, and display preferences.
- **Cognitive accessibility:** Maintain predictable navigation, consistent interactions, and clear workflows.
- **Accessible documentation:** Provide well-structured documentation with descriptive links, meaningful headings, and text alternatives for informative images.

Accessibility should be considered when introducing new features and improving existing functionality.

## Contributor expectations

All contributors are encouraged to consider accessibility when designing, developing, reviewing, or documenting changes.

For user-facing contributions, contributors should:

- Prefer semantic HTML and native accessible components wherever possible.
- Ensure interactive elements can be accessed and operated using a keyboard.
- Provide meaningful accessible names and labels for interactive controls.
- Maintain a logical focus order and visible keyboard focus indicators.
- Avoid relying solely on color, icons, sound, or visual positioning to communicate information.
- Provide text alternatives for meaningful images and visualizations.
- Ensure loading states, query results, notifications, and error messages are accessible to assistive technologies.
- Use clear and inclusive language in user interfaces and documentation.
- Avoid introducing unnecessary animations, unexpected focus changes, or inaccessible interaction patterns.
- Consider accessibility when introducing or updating third-party components.

### Accessibility testing

Where applicable, contributors should perform accessibility checks before submitting a pull request, including:

- Keyboard-only navigation.
- Screen reader testing of affected workflows.
- Color contrast verification.
- Browser zoom and responsive layout testing.
- Form labels, validation messages, and error handling.
- Focus management and dynamic content announcements.

Contributors should run any accessibility-related automated checks configured in the repository.

Automated accessibility testing is encouraged but should not replace manual testing, as automated tools cannot identify every accessibility barrier.

### Pull request expectations

For changes affecting the user experience, contributors should include relevant accessibility information in their pull request description, such as:

- Accessibility considerations addressed by the change.
- Manual and automated accessibility checks performed.
- Browsers or assistive technologies used during testing.
- Known accessibility limitations introduced or remaining.
- Related accessibility issues, where applicable.

Maintainers should consider accessibility findings during code reviews and prioritize addressing significant barriers before merging affected changes.

## Reporting accessibility issues

If you encounter an accessibility barrier while using or contributing to `nlqueries`, please report it through the repository's [GitHub Issues](../../issues) page.

If the repository provides an accessibility-specific issue template, please use it. Otherwise, create a regular issue and indicate that it relates to accessibility.

When reporting an issue, the following information may help us investigate:

- A description of the accessibility barrier.
- The feature, page, or workflow affected.
- Steps to reproduce the issue.
- Expected and actual behavior.
- How the issue affects your ability to complete the task.
- Browser and operating system, including versions where available.
- Assistive technology or input method used, if relevant.
- Screenshots or recordings, if you are comfortable providing them.
- Any workaround you have identified.

Providing all of this information is not required. We welcome reports even when reproduction steps or technical details are unavailable.

You are not required to disclose a disability, medical condition, or other personal information to report an accessibility issue.

If GitHub Issues itself presents an accessibility barrier, you may contact the project maintainers through an alternative contact method, where one is documented in the repository.

### Severity

Accessibility issues may be classified according to their impact on a user's ability to access information or complete a task.

| Severity | Description | Example |
|---|---|---|
| Critical | Prevents users from completing an essential task, with no reasonable workaround. | A keyboard-only user cannot submit a query. |
| High | Creates a significant barrier to completing an important task. | A screen reader user cannot understand generated query results. |
| Medium | Makes a task difficult or inefficient but does not completely prevent completion. | Keyboard focus order is inconsistent or confusing. |
| Low | Causes a limited accessibility or usability issue without substantially affecting task completion. | A supplementary link has an unclear accessible name. |

Severity should be determined by the impact on users rather than the technical complexity of the fix.

Reporters are not required to assign a severity level. Maintainers may assign or update severity during issue triage.

### How we respond

When an accessibility issue is reported, we aim to:

1. Acknowledge the report as maintainer availability permits.
2. Review the reported barrier and its impact on users.
3. Request additional information when necessary.
4. Determine the severity and appropriate priority.
5. Provide a workaround or alternative approach when available.
6. Track the issue and communicate meaningful progress through the issue discussion.
7. Validate the accessibility improvement before closing the issue.

Where appropriate, reporters may be invited to verify that a proposed fix addresses the barrier they experienced.

Resolution timelines may vary depending on severity, complexity, dependencies, and maintainer availability. Critical barriers should receive priority over minor accessibility improvements.

## Ownership and maintenance

Accessibility is a shared responsibility among project maintainers, contributors, designers, developers, and reviewers.

Project maintainers are responsible for coordinating accessibility efforts, including:

- Reviewing and prioritizing reported accessibility issues.
- Encouraging accessible design and development practices.
- Considering accessibility during pull request reviews.
- Maintaining accessibility-related documentation.
- Identifying opportunities for accessibility testing and improvements.
- Tracking known accessibility limitations.
- Ensuring accessibility responsibilities are transferred when maintainership changes.

We aim to review this document at least annually and whenever significant changes are made to the project's user interface, architecture, or accessibility practices.

## Supported environments

We aim to provide an accessible experience across commonly used browsers, operating systems, devices, and assistive technologies.

Our intended accessibility testing coverage includes, where applicable:

| Category | Target environments |
|---|---|
| Browsers | Google Chrome, Microsoft Edge, Mozilla Firefox, Safari |
| Operating systems | Windows, macOS, Linux |
| Screen readers | NVDA, JAWS, VoiceOver, TalkBack |
| Input methods | Keyboard, mouse, touch, assistive input devices |
| Devices | Desktop, laptop, tablet, and mobile devices |
| Display preferences | Browser zoom, text scaling, high contrast, and reduced motion |

These environments represent intended testing coverage rather than a verified compatibility matrix.

Accessibility support may vary depending on browser versions, operating systems, assistive technologies, and third-party dependencies.

Verified testing results and environment-specific limitations should be documented as they become available.

## Known limitations

Accessibility is an ongoing effort, and some areas of the project may require further evaluation or improvement.

Particular attention should be given to:

- Dynamically generated query responses.
- Complex data tables and interactive visualizations.
- Loading states and asynchronous content updates.
- Keyboard navigation within custom interactive components.
- Screen reader announcements for dynamically generated content.
- Accessibility of third-party libraries and components.

These areas represent potential accessibility risks and are not necessarily confirmed accessibility barriers.

Confirmed limitations should be documented in the repository's issue tracker, including their impact on users and any available workarounds.

A lack of documented accessibility issues should not be interpreted as confirmation that the project is free of accessibility barriers.

## Feedback and improvements

We welcome feedback from users, contributors, accessibility practitioners, and the wider community.

You can contribute to improving accessibility by:

- Reporting accessibility barriers.
- Suggesting improvements to existing features.
- Contributing accessibility fixes and tests.
- Improving documentation and contributor guidance.
- Sharing feedback based on assistive technology usage.
- Proposing improvements to this accessibility statement.

Suggestions may be submitted through GitHub Issues or pull requests.

If you are currently experiencing an accessibility barrier, please follow the [Reporting accessibility issues](#reporting-accessibility-issues) process.

We recognize that accessibility is a continuous process rather than a one-time achievement. Our goal is to make `nlqueries` increasingly accessible, inclusive, and usable for everyone.
